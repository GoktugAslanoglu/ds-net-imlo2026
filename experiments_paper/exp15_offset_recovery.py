"""Controlled test of row/column-offset recovery on synthetic fields."""

import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .ds_layers import SpatialDSLayer


def fields(count, size, seed):
    generator = torch.Generator().manual_seed(seed)
    coords = torch.arange(size, dtype=torch.float32) / size * (2 * math.pi)
    # Frequencies in both dimensions exclude purely additive row/column terms.
    shape = (count, 4, 1, 1)
    fy = torch.randint(1, 5, shape, generator=generator)
    fx = torch.randint(1, 5, shape, generator=generator)
    phase = torch.rand(shape, generator=generator) * (2 * math.pi)
    amplitude = 0.25 + 0.75 * torch.rand(shape, generator=generator)
    waves = amplitude * torch.cos(fy * coords[:, None] + fx * coords + phase)
    clean = waves.sum(dim=1, keepdim=True)
    row = torch.randn(count, 1, size, 1, generator=generator)
    col = torch.randn(count, 1, 1, size, generator=generator)
    offsets = (row + col) / math.sqrt(2)
    # A different corruption family, deliberately absent during training.
    centers = torch.randint(0, size, (count, 2, 1, 1), generator=generator)
    pixels = torch.arange(size, dtype=torch.float32)
    dy = (pixels[:, None] - centers[:, :1]).abs()
    dx = (pixels - centers[:, 1:]).abs()
    dy, dx = torch.minimum(dy, size - dy), torch.minimum(dx, size - dx)
    bump = torch.exp(-(dy.square() + dx.square()) / 8)
    signs = 2 * torch.randint(0, 2, (count, 1, 1, 1), generator=generator) - 1
    return clean, offsets, signs * bump


def mean_level(x):
    residual = x - x.mean(dim=-1, keepdim=True)
    return residual - residual.mean(dim=-2, keepdim=True)


class RecoveryNet(nn.Module):
    def __init__(self, mode, width=16):
        super().__init__()
        self.stem = nn.Conv2d(1, width, 3, padding=1, padding_mode="circular")
        self.update = nn.Conv2d(width, width, 3, padding=1, padding_mode="circular")
        self.head = nn.Conv2d(width, 1, 3, padding=1, padding_mode="circular")
        self.mode = mode
        self.level = SpatialDSLayer(width) if mode == "DS CNN" else nn.Identity()

    def forward(self, inputs):
        x = F.gelu(self.stem(inputs))
        update = self.update(x)
        update = mean_level(update) if self.mode == "Mean CNN" else self.level(update)
        return self.head(F.gelu(x + update))


def fit(mode, seed, inputs, clean, epochs):
    torch.manual_seed(seed)
    model = RecoveryNet(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    generator = torch.Generator().manual_seed(seed + 500)
    start = time.perf_counter()
    for _ in range(epochs):
        for batch in torch.randperm(len(inputs), generator=generator).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss = (model(inputs[batch]) - clean[batch]).square().mean()
            loss.backward()
            optimizer.step()
    return model.eval(), time.perf_counter() - start


def evaluate(predict, inputs, truth):
    with torch.inference_mode():
        prediction = torch.cat([predict(batch) for batch in inputs.split(32)])
        error = prediction - truth
        mse = error.square().mean().item()
        q95 = torch.quantile(error.abs().flatten(1).amax(1), 0.95).item()
    if not (math.isfinite(mse) and math.isfinite(q95)):
        raise RuntimeError("Non-finite prediction metric")
    return mse, q95


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/offset_recovery"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train_count, test_count, epochs = (32, 16, 1) if args.quick else (512, 256, 30)
    seeds = (0, 1, 2)
    clean, offsets, _ = fields(train_count, 24, 1401)
    strengths = 0.75 * torch.rand(train_count, 1, 1, 1, generator=torch.Generator().manual_seed(1402))
    train_inputs = clean + strengths * offsets
    target, test_offsets, bump = fields(test_count, 24, 1501)
    axis_signal = target + 0.75 * test_offsets
    tests = {
        "clean": (target, target),
        "in_range_offsets_0.75": (axis_signal, target),
        "strong_offsets_1.5": (target + 1.5 * test_offsets, target),
        "localized_bump": (target + 2.0 * bump, target),
        "valid_axis_signal": (axis_signal, axis_signal),
    }
    identity_error = (mean_level(tests["strong_offsets_1.5"][0]) - target).abs().max().item()
    if identity_error > 1e-5:
        raise RuntimeError(f"Additive-offset control failed: {identity_error}")

    def scores(name, seed, params, seconds, predict):
        result = []
        for condition, (inputs, truth) in tests.items():
            mse, q95 = evaluate(predict, inputs, truth)
            result.append(dict(model=name, seed=seed, parameters=params, condition=condition,
                               mse=mse, q95_sample_max_abs=q95, training_seconds=seconds))
        return result

    fixed_ds = SpatialDSLayer(1, learnable_beta=False, gating=False, scaling=False).eval()
    rows = scores("Identity", None, 0, 0, nn.Identity())
    rows += scores("Two-way mean", None, 0, 0, mean_level)
    rows += scores("Direct DS (fixed)", None, 0, 0, fixed_ds)
    for mode in ("Plain CNN", "Mean CNN", "DS CNN"):
        for seed in seeds:
            model, seconds = fit(mode, seed, train_inputs, clean, epochs)
            params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            rows += scores(mode, seed, params, seconds, model)
            print(f"{mode}, seed {seed}: {params} parameters, {seconds:.1f} s", flush=True)
    keys = dict.fromkeys((row["model"], row["condition"]) for row in rows)
    summary = []
    for model, condition in keys:
        group = [row for row in rows if (row["model"], row["condition"]) == (model, condition)]
        mses = [row["mse"] for row in group]
        tails = [row["q95_sample_max_abs"] for row in group]
        summary.append(dict(model=model, condition=condition, parameters=group[0]["parameters"],
                            runs=len(group), mse_mean=statistics.mean(mses),
                            mse_sample_sd=statistics.stdev(mses) if len(group) > 1 else None,
                            q95_sample_max_abs_mean=statistics.mean(tails),
                            q95_sample_max_abs_sample_sd=statistics.stdev(tails) if len(group) > 1 else None))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "runs.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    config = dict(torch=torch.__version__, device="cpu", threads=2, grid=[24, 24],
                  train_count=train_count, test_count=test_count, epochs=epochs,
                  seeds=list(seeds), quick=args.quick, mean_projection_max_abs_error=identity_error)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
