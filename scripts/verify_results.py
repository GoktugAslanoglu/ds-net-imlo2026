"""Validate and summarize all recorded DS-Net benchmark results."""

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results" / "benchmarks"


def load_jsonl_records(name, total, seeds=None):
    path = ROOT / name / "runs.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    grouped = defaultdict(dict)
    for row in rows:
        model, seed = row["model"], row["seed"]
        assert seed not in grouped[model], (name, model, seed)
        assert all(math.isfinite(value) for value in row["metrics"].values()), (name, model)
        grouped[model][seed] = row
    assert len(rows) == total, (name, len(rows))
    if seeds is not None:
        assert all(set(group) == seeds for group in grouped.values()), name
    return grouped


def load_csv_summary(filename):
    path = ROOT / filename
    data = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            mean = float(row["mean"])
            sd = float(row["sample_std"])
            assert math.isfinite(mean) and math.isfinite(sd), (filename, row)
            data[row["model"]][row["metric"]] = (mean, sd)
    assert data, filename
    return data


def main():
    burgers = load_csv_summary("exp02_burgers_operator.csv")
    print("Viscous Burgers 64x64 PDE (ID MSE / OOD MSE, 3 seeds):")
    for model in (
        "FNO-2D",
        "Spatial DS-Net (Ours)",
        "ConvGRU (Recurrent)",
        "Dilated ResNet-2D",
        "ResNet-2D (Baseline)",
        "Plain ConvNet (No Skip)",
    ):
        id_m, id_s = burgers[model]["id_mse"]
        ood_m, ood_s = burgers[model]["ood_mse"]
        print(f"  {model:24} ID={id_m:.6f}+/-{id_s:.6f}  OOD={ood_m:.5f}+/-{ood_s:.5f}")

    ablation = load_csv_summary("exp03_ds_ablation.csv")
    print("DS Component Ablation (Burgers MSE, 3 seeds):")
    for variant in ("Full DS (x->t)", "Fixed beta=15", "Simultaneous"):
        m, s = ablation[variant]["mse"]
        print(f"  {variant:24} {m:.6f}+/-{s:.6f}")

    load_csv_summary("exp01_static_shocks.csv")
    load_csv_summary("exp07_factorial.csv")
    load_csv_summary("exp08_resolution_ood.csv")

    gray = load_csv_summary("exp04_clean_grayscale.csv")
    print("Grayscale Vision (DS-Net accuracy, 3 seeds):")
    for ds in ("mnist", "fashion_mnist", "usps"):
        m, s = gray[f"{ds}/Spatial DS-Net (Ours)"]["test_accuracy"]
        print(f"  {ds:24} {m:.2f} +/- {s:.2f}%")

    sample_eff = [
        json.loads(line)
        for line in (ROOT / "exp06_sample_efficiency.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(sample_eff) >= 18

    stl = load_jsonl_records("stl10", 18, {0, 1})
    print("STL-10 96x96 (18 runs, seeds 0-1):")
    summary = []
    for model, group in stl.items():
        values = [row["metrics"]["test_accuracy"] for row in group.values()]
        params = {row["parameters"] for row in group.values()}
        assert len(params) == 1 and 46000 <= next(iter(params)) <= 54000
        summary.append((statistics.mean(values), statistics.stdev(values), model))
    for mean, sd, model in sorted(summary, reverse=True):
        print(f"  {mean:6.2f} +/- {sd:.2f}%  {model}")

    load_jsonl_records("fashion_accuracy", 11, {0})
    timing = load_jsonl_records("fashion_latency", 470)
    print("NVIDIA L4 FP32 Latency (Fashion-MNIST, 5 trials):")
    for key in (
        "eager/fp32/b1/Spatial DS-Net (Ours)",
        "fused_triton/fp32/b1/Spatial DS-Net (Fused Triton)",
        "eager/fp32/b1/ResNet-2D (Baseline)",
        "eager/fp32/b64/Spatial DS-Net (Ours)",
        "fused_triton/fp32/b64/Spatial DS-Net (Fused Triton)",
        "eager/fp32/b64/ResNet-2D (Baseline)",
    ):
        group = timing[key]
        assert len(group) == 5
        p50 = statistics.mean(row["metrics"]["cuda_event_ms_p50"] for row in group.values())
        print(f"  {key:52} {p50:.3f} ms")


if __name__ == "__main__":
    main()
