"""Distil OpenVoice's pair of flows using source-window-disjoint film excerpts."""
import argparse
from collections import defaultdict
import json
import random
import time

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from settings import DATA, FILMS
from voice import FlowStudent, FULL_STUDENT_FILE, STUDENT_FILE, converter

SEED = 20261204
HOLDOUT = {
    "spring_1_350": "validation", "spring_1_3143": "validation",
    "spring_1_1032": "test", "spring_1_120": "test",
    "river_1_1165": "validation", "river_2_3190": "validation",
    "river_2_4760": "test", "river_2_5210": "test",
    "lantern_1_4170": "validation", "lantern_1_5670": "test",
    "lantern_1_6000": "test",
    "mood_1_260": "validation", "mood_1_2145": "validation",
    "mood_1_4020": "test", "mood_1_3000": "test",
}
SOUND_FILMS = ("spring", "river", "mood", "lantern")


def usable(row):
    return (row["end"] - row["start"] >= 1.25 and row["overlap"] < .1 and
            row["rms"] > .008 and len(row["text"]) >= 3 and "BGM" not in row["event"])


def select():
    groups = defaultdict(list)
    for film in SOUND_FILMS:
        path = DATA / f"catalogue_{film}.json"
        if not path.exists():
            continue
        records = json.loads(path.read_text())["segments"]
        held_out = [row for row in records if row["window"] in HOLDOUT]
        for row in records:
            split = HOLDOUT.get(row["window"], "train")
            if any(row["part"] == h["part"] and split != HOLDOUT[h["window"]]
                   and row["start"] < h["end"] + 1 and h["start"] < row["end"] + 1
                   for h in held_out):
                continue
            if usable(row):
                groups[split].append(row)
    return groups


def full_training_rows():
    rows = []
    for film in SOUND_FILMS:
        path = DATA / f"catalogue_{film}_full.json"
        if not path.is_file():
            raise RuntimeError(f"Missing full speech catalogue: {path.name}")
        windows = FILMS[film]["windows"]
        windows = windows if film == "river" else [windows]
        held_out = [(part, a - 1, a + duration + 1) for part, entries in enumerate(windows, 1)
                    for a, duration in entries if f"{film}_{part}_{a}" in HOLDOUT]
        for row in json.loads(path.read_text())["segments"]:
            if usable(row) and not any(part == row["part"] and row["start"] < end and row["end"] > start
                                        for part, start, end in held_out):
                rows.append(row)
    return rows


def read(row):
    x, rate = sf.read(DATA / row["path"], dtype="float32")
    return x[:round(5.0 * rate)], rate


def make_pairs(groups, limit, balanced=False):
    started = time.monotonic()
    rng = random.Random(SEED)
    teacher = converter()
    products = {}
    for split, rows in groups.items():
        order = sorted(rows, key=lambda row: row["id"])
        rng.shuffle(order)
        if split == "train":
            if balanced:
                by_film = [[row for row in order if row["film"] == film] for film in SOUND_FILMS]
                order = [row for group in by_film for row in group[:limit // len(SOUND_FILMS)]]
                rng.shuffle(order)
            else:
                order = order[:limit]
        if not order:
            raise RuntimeError(f"No eligible speech for {split}.")
        source_cache = {}
        pairs = []
        for index, row in enumerate(order):
            pool = [r for r in rows if r["window"] != row["window"] and
                    (r["film"], r["cluster"]) != (row["film"], row["cluster"])]
            if not pool:
                continue
            # Select one same-film target and one different-film target when available.
            same = [r for r in pool if r["film"] == row["film"]]
            cross = [r for r in pool if r["film"] != row["film"]]
            targets = [rng.choice(p) for p in (same, cross) if p] or [rng.choice(pool)]
            x, rate = read(row)
            src = teacher.speaker(x, rate)
            z, mask = teacher.latent(x, rate, src)
            for target in targets:
                target_id = target["id"]
                if target_id not in source_cache:
                    y, sr = read(target)
                    source_cache[target_id] = teacher.speaker(y, sr)
                tgt = source_cache[target_id]
                out = teacher.teacher(z, mask, src, tgt)
                # Clone inference tensors into ordinary tensors before training.
                pairs.append({"source": row["id"], "target": target_id,
                              "source_window": row["window"], "target_window": target["window"],
                              "source_language": row["language"], "target_language": target["language"],
                              "z": z.squeeze(0).clone(), "target_z": out.squeeze(0).clone(),
                              "src": src.reshape(-1).clone(), "tgt": tgt.reshape(-1).clone()})
            if (index+1) % 12 == 0:
                print(f"Teacher {split} {index+1}/{len(order)}", flush=True)
        products[split] = pairs
    print("Teacher cache", {k: len(v) for k, v in products.items()},
          f"in {time.monotonic()-started:.1f}s", flush=True)
    return products


def package_batch(entries, device, rng=None):
    maximum = min(192 if rng else 720, max(v["z"].size(-1) for v in entries))
    batches, targets, masks, srcs, tgts = [], [], [], [], []
    for row in entries:
        length = row["z"].size(-1)
        offset = rng.randrange(length-maximum+1) if rng and length > maximum else 0
        src, tgt = [row[key][:, offset:offset+maximum] for key in ("z", "target_z")]
        pad = maximum - src.size(-1)
        batches.append(F.pad(src, (0, pad)))
        targets.append(F.pad(tgt, (0, pad)))
        masks.append(F.pad(torch.ones(src.size(-1)), (0, pad)))
        srcs.append(row["src"])
        tgts.append(row["tgt"])
    return tuple(torch.stack(v).to(device) for v in (batches, targets, masks, srcs, tgts))


def errors(p, expected, mask, scale):
    error = ((p - expected) / scale).square().mean(dim=1)
    return (error * mask).sum() / mask.sum().clamp_min(1)


def evaluate(net, entries, device, scale):
    net.eval()
    total, baseline, count = 0.0, 0.0, 0
    with torch.inference_mode():
        for i in range(0, len(entries), 4):
            batch = entries[i:i+4]
            z, target, mask, a, b = package_batch(batch, device)
            n = len(batch)
            total += n * float(errors(net(z, a, b), target, mask, scale))
            baseline += n * float(errors(z, target, mask, scale))
            count += n
    return total / count, baseline / count


def train(pairs, steps, delta_weight, ablation, full, scale_rows):
    started = time.monotonic()
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rng = random.Random(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    scale = torch.cat([p["z"] for p in scale_rows], dim=1).std(1).clamp_min(.2)
    scale = scale[None, :, None].to(device)
    net = FlowStudent().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0011, weight_decay=.0001)
    best = float("inf")
    history = []
    for step in range(steps + 1):
        if step % 50 == 0 or step == steps:
            val, base = evaluate(net, pairs["validation"], device, scale)
            print(step, "validation", round(val, 6), "identity", round(base, 6), flush=True)
            history.append({"step": step, "value": val, "identity": base})
            if val < best:
                best = val
                savestate = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
                beststep = step
        if step == steps:
            break
        net.train()
        z, target, mask, a, b = package_batch(rng.choices(pairs["train"], k=6), device, rng)
        pred = net(z, a, b)
        loss = errors(pred, target, mask, scale)
        if delta_weight:
            loss += delta_weight * errors(pred.diff(dim=2), target.diff(dim=2), mask[:, 1:], scale)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        optimizer.step()
    net.load_state_dict(savestate)
    val, val_base = evaluate(net, pairs["validation"], device, scale)
    test, test_base = evaluate(net, pairs["test"], device, scale)
    report = {"model": "FiLM residual TCN student for OpenVoice V2 bidirectional flows",
              "parameters": sum(p.numel() for p in net.parameters()), "backend": device,
              "first_difference_weight": delta_weight,
              "training_catalogue": "full" if full else "sampled",
              "counts": {k: len(v) for k, v in pairs.items()}, "best_step": beststep,
              "validation_latent_mse": val, "validation_identity_mse": val_base,
              "test_latent_mse": test, "test_identity_mse": test_base,
              "training_seconds": time.monotonic() - started, "validation": history,
              "scope": "teacher latent agreement on temporally held-out excerpts, not listener ratings",
              "holdout_windows": HOLDOUT,
              "pairs": {k: [{a: val for a, val in p.items() if not torch.is_tensor(val)}
                            for p in v] for k, v in pairs.items()}}
    tag = "_full" if full else ""
    if not ablation:
        weights = FULL_STUDENT_FILE if full else STUDENT_FILE
        staged = weights.with_suffix(".tmp")
        torch.save({"model": savestate}, staged)
        staged.replace(weights)
    report_file = DATA / f"voice_training{tag}{'_ablation' if ablation else ''}.json"
    report_file.write_text(json.dumps(report, indent=2))
    print("Final", {k: v for k, v in report.items() if k not in ("pairs", "validation")},
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-segments", type=int, default=60)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--ablation", action="store_true", help="Evaluate latent loss without first differences.")
    parser.add_argument("--train-full", action="store_true", help="Train on the full indexes with the existing held-out pairs.")
    args = parser.parse_args()
    sample_cache = DATA / "distillation_pairs.pt"
    cache = DATA / "distillation_pairs_full.pt" if args.train_full else sample_cache
    if args.reuse:
        pairs = torch.load(cache, weights_only=True, map_location="cpu")
    else:
        if args.train_full:
            pairs = torch.load(sample_cache, weights_only=True, map_location="cpu")
            pairs.update(make_pairs({"train": full_training_rows()}, args.training_segments, balanced=True))
        else:
            pairs = make_pairs(select(), args.training_segments)
        torch.save(pairs, cache)
    scale_rows = torch.load(sample_cache, weights_only=True, map_location="cpu")["train"] if args.train_full else pairs["train"]
    train(pairs, args.steps, 0 if args.ablation else .07, args.ablation, args.train_full, scale_rows)
