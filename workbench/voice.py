"""OpenVoice v2 conversion and a conditioned student for its latent flow."""
from functools import lru_cache
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from media import changed_rate, samples_exact
from settings import ROOT, WEIGHTS, DATA

VOICE_RATE = 22050
HOP = 256
LATENT = 192
STYLE = 256
STUDENT_FILE = DATA / "flow_student.pt"
FULL_STUDENT_FILE = DATA / "flow_student_full.pt"


class ResidualBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.filter = nn.Conv1d(width, width, 5, padding=2 * dilation,
                                dilation=dilation, groups=width)
        self.mix = nn.Conv1d(width, width, 1)
        self.norm = nn.GroupNorm(8, width)

    def forward(self, x, gain, bias):
        y = self.norm(self.filter(x))
        return x + self.mix(F.silu(y * (1 + gain) + bias))


class FlowStudent(nn.Module):
    """A same-length residual over the frozen posterior, with separate timbre controls."""
    def __init__(self, width=96):
        super().__init__()
        self.start = nn.Conv1d(LATENT, width, 1)
        self.condition = nn.Sequential(nn.Linear(STYLE * 3, 128), nn.SiLU(),
                                       nn.Linear(128, width * 2))
        self.blocks = nn.ModuleList(ResidualBlock(width, d) for d in (1, 2, 4, 8, 16))
        self.end = nn.Conv1d(width, LATENT, 1)
        nn.init.zeros_(self.end.weight)
        nn.init.zeros_(self.end.bias)

    def forward(self, z, source, target):
        assert source.ndim == target.ndim == 2
        delta = target - source
        conditioning = torch.cat((source, target, delta), dim=1)
        gain, bias = (self.condition(conditioning)[:, :, None] * .4).chunk(2, dim=1)
        x = self.start(z)
        for block in self.blocks:
            x = block(x, gain, bias)
        # Identity is exact when both embeddings are the same.
        gate = (delta.square().mean(dim=1).sqrt() / .35).clamp(0, 1)[:, None, None]
        return z + gate * self.end(x)


class Converter:
    def __init__(self):
        # Only the official conversion network is required. The TTS and
        # phonemizer stack is unnecessary for speech-to-speech conversion.
        sys.path.insert(0, str(ROOT / "models" / "OpenVoice"))
        from openvoice.models import SynthesizerTrn
        from openvoice.mel_processing import spectrogram_torch
        import json
        path = WEIGHTS / "openvoice-v2"
        config = json.loads((path / "config.json").read_text())
        self.device = torch.device("cpu")
        self.spectrogram = spectrogram_torch
        self.net = SynthesizerTrn(0, 513, n_speakers=0, **config["model"])
        state = torch.load(path / "checkpoint.pth", map_location=self.device, weights_only=True)
        self.net.load_state_dict(state["model"], strict=True)
        self.net.requires_grad_(False).eval().to(self.device)

    def spec(self, wave):
        x = torch.as_tensor(np.ascontiguousarray(wave), dtype=torch.float32,
                            device=self.device).reshape(1, -1)
        if x.size(-1) < 1024:
            x = F.pad(x, (0, 1024 - x.size(-1)))
        return self.spectrogram(x, 1024, VOICE_RATE, HOP, 1024, center=False)

    @torch.inference_mode()
    def speaker(self, wave, rate):
        signal = changed_rate(wave, rate, VOICE_RATE)
        spec = self.spec(signal)
        return self.net.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)

    @torch.inference_mode()
    def latent(self, wave, rate, source):
        spec = self.spec(changed_rate(wave, rate, VOICE_RATE))
        length = torch.tensor([spec.size(-1)], device=self.device)
        if self.net.zero_g:
            g = torch.zeros_like(source)
        else:
            g = source
        _, z, _, mask = self.net.enc_q(spec, length, g=g, tau=0.0)
        return z, mask

    @torch.inference_mode()
    def teacher(self, z, mask, source, target):
        shared = self.net.flow(z, mask, g=source)
        return self.net.flow(shared, mask, g=target, reverse=True)

    @torch.inference_mode()
    def decode(self, h, mask, target):
        g = torch.zeros_like(target) if self.net.zero_g else target
        return self.net.dec(h * mask, g=g)[0, 0].float().cpu().numpy()

    @torch.inference_mode()
    def render(self, wave, rate, target, student=False, source=None, strength=1.0):
        src = self.speaker(wave, rate) if source is None else source
        tgt = torch.lerp(src, target.to(self.device), strength)
        z, mask = self.latent(wave, rate, src)
        if student:
            net = load_student("full" if student == "full" else "sample")
            h = net(z, src.squeeze(-1), tgt.squeeze(-1))
        else:
            h = self.teacher(z, mask, src, tgt)
        output = self.decode(h, mask, tgt)
        return samples_exact(changed_rate(output, VOICE_RATE, rate), len(wave))


@lru_cache(maxsize=1)
def converter():
    torch.set_num_threads(4)
    return Converter()


@lru_cache(maxsize=2)
def load_student(variant="sample"):
    net = FlowStudent()
    path = FULL_STUDENT_FILE if variant == "full" else STUDENT_FILE
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return net.eval()


def robust_consensus(embeddings):
    if len(embeddings) == 1:
        return embeddings[0]
    values = torch.cat(embeddings, dim=0).squeeze(-1)
    cosines = F.normalize(values, dim=1) @ F.normalize(values, dim=1).T
    support = cosines.median(dim=1).values
    # Weight the examples that agree with the rest of the enrolment.
    weights = (support * 8).softmax(0)
    return (weights[:, None] * values).sum(0)[None, :, None]
