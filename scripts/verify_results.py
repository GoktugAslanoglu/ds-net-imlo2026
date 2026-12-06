"""Validate and summarize the recorded benchmark and offset-recovery results."""

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1] / "results"


def load_records(name, total, seeds=None):
    path = ROOT / "benchmarks" / name / "runs.jsonl"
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


def accuracy_report(name, total, seeds):
    groups = load_records(name, total, seeds)
    summary = []
    for model, group in groups.items():
        values = [row["metrics"]["test_accuracy"] for row in group.values()]
        params = {row["parameters"] for row in group.values()}
        assert len(params) == 1 and 46000 <= next(iter(params)) <= 54000
        summary.append((statistics.mean(values), statistics.stdev(values), model))
    print(f"{name} ({total} runs):")
    for mean, sd, model in sorted(summary, reverse=True):
        print(f"  {mean:6.2f} +/- {sd:.2f}%  {model}")


def offset_report(path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    assert config["quick"] is False and config["epochs"] == 30
    with (path / "runs.csv").open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with (path / "summary.csv").open(newline="", encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    groups = defaultdict(dict)
    for row in rows:
        key = row["model"], row["condition"]
        assert row["seed"] not in groups[key], key
        assert all(math.isfinite(float(row[metric])) for metric in
                   ("mse", "q95_sample_max_abs", "training_seconds")), key
        groups[key][row["seed"]] = row
    assert len(rows) == 60 and len(groups) == len(summary) == 30
    assert len({(row["model"], row["condition"]) for row in summary}) == 30
    print("Offset recovery (held-out MSE):")
    for row in summary:
        model, condition = row["model"], row["condition"]
        group = groups[model, condition]
        assert set(group) == ({"0", "1", "2"} if model.endswith("CNN") else {""})
        assert len(group) == int(row["runs"])
        for metric in ("mse", "q95_sample_max_abs"):
            values = [float(run[metric]) for run in group.values()]
            assert math.isclose(statistics.mean(values), float(row[f"{metric}_mean"]))
            if len(group) > 1:
                assert math.isclose(statistics.stdev(values), float(row[f"{metric}_sample_sd"]))
        print(f"  {model:18} {condition:24} {float(row['mse_mean']):.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset-dir", type=Path, default=ROOT / "offset_recovery")
    offset_report(parser.parse_args().offset_dir)
    accuracy_report("stl10", 18, {0, 1})
    load_records("fashion_accuracy", 11, {0})
    timing = load_records("fashion_latency", 470)
    for model in ("Spatial DS-Net (Ours)", "ResNet-2D (Baseline)"):
        for batch in (1, 64):
            group = timing[f"eager/fp32/b{batch}/{model}"]
            assert len(group) == 5
            p50 = statistics.mean(row["metrics"]["cuda_event_ms_p50"] for row in group.values())
            print(f"Fashion FP32 batch {batch}, {model}: {p50:.3f} ms")
