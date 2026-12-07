"""Export the deterministic OpenVoice V2 converter and role conditioning for the web."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
import torch
from torch import nn


class Conversion(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, spec, target, strength):
        source = self.net.ref_enc(spec.transpose(1, 2)).unsqueeze(-1)
        goal = source + strength * (target - source)
        mask = torch.ones_like(spec[:, :1, :])
        enc = self.net.enc_q
        latent = enc.enc(enc.pre(spec), mask, g=torch.zeros_like(source))
        mean = enc.proj(latent)[:, :enc.out_channels, :]
        shared = self.net.flow(mean, mask, g=source)
        changed = self.net.flow(shared, mask, g=goal, reverse=True)
        return self.net.dec(changed, g=torch.zeros_like(goal)).reshape(-1)


def compress(graph):
    """Store large convolution and recurrent weights in per-axis int8."""
    initializers = []
    loads = []
    for tensor in graph.initializer:
        shape = tuple(tensor.dims)
        if tensor.data_type != onnx.TensorProto.FLOAT or len(shape) < 2 or np.prod(shape) < 16384:
            initializers.append(tensor)
            continue
        values = numpy_helper.to_array(tensor)
        axes = tuple(range(1, values.ndim))
        scale = np.maximum(np.max(np.abs(values), axis=axes) / 127, 1e-8).astype(np.float32)
        q = np.round(values / scale.reshape((-1,) + (1,) * len(axes))).clip(-127, 127).astype(np.int8)
        names = [tensor.name + suffix for suffix in (".int8", ".scale", ".zero")]
        initializers.extend(numpy_helper.from_array(data, name) for data, name in
                            zip((q, scale, np.zeros(scale.shape, dtype=np.int8)), names))
        loads.append(helper.make_node("DequantizeLinear", names, [tensor.name], axis=0))
    original = list(graph.node)
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    del graph.node[:]
    graph.node.extend(loads + original)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbench", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "docs/models/voice")
    args = parser.parse_args()
    sys.path.insert(0, str(args.workbench.resolve()))
    from roles import reference
    from voice import converter

    target_dir = args.output
    target_dir.mkdir(parents=True, exist_ok=True)
    vc = converter()
    assert vc.net.zero_g
    transform = Conversion(vc.net).eval()
    torch.manual_seed(17)
    target = reference("spring")["speaker"].clone()
    strength = torch.tensor([1.0])
    with TemporaryDirectory() as temporary:
        full = Path(temporary) / "converter.onnx"
        torch.onnx.export(
            transform, (torch.rand(1, 513, 90), target, strength), str(full),
            input_names=["spectrogram", "target", "strength"], output_names=["waveform"],
            dynamic_axes={"spectrogram": {2: "frames"}, "waveform": {0: "samples"}},
            opset_version=17, dynamo=False,
        )
        model = onnx.load(full)
        compress(model.graph)
        onnx.checker.check_model(model)
        compact = target_dir / "openvoice-v2-int8.onnx"
        onnx.save(model, compact)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    runtime = ort.InferenceSession(str(compact), sess_options=options, providers=["CPUExecutionProvider"])
    for frames in (56, 130):
        spec = torch.rand(1, 513, frames)
        with torch.inference_mode():
            expected = transform(spec, target, strength).numpy()
        actual, = runtime.run(None, {"spectrogram": spec.numpy(), "target": target.numpy(),
                                     "strength": strength.numpy()})
        assert actual.shape == expected.shape and np.isfinite(actual).all()
        err = np.sqrt(np.mean((expected - actual) ** 2))
        print(f"{frames} frames: waveform RMSE {err:.5f}", flush=True)
    roles = {name: reference(name)["speaker"].reshape(-1).tolist()
             for name in ("spring", "river", "lantern", "mood")}
    (target_dir / "roles.json").write_text(json.dumps(roles, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
