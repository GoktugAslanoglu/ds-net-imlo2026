from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DS_NAME = "Spatial DS-Net (Ours)"
FUSED_NAME = "Spatial DS-Net (Fused Triton)"
RESNET_NAME = "ResNet-2D (Baseline)"


def load_runs(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(path)
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array) or not np.isfinite(array).all():
        raise RuntimeError("Missing or non-finite report values.")
    return (
        float(array.mean()),
        float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    )


def validate_unique(runs: list[dict], label: str) -> None:
    keys = [(run["model"], int(run["seed"])) for run in runs]
    if len(keys) != len(set(keys)):
        raise RuntimeError(f"Duplicate model/seed records in {label}.")


def accuracy_summary(runs: list[dict]) -> dict[str, dict[str, float]]:
    selected = [
        run for run in runs if run["model"].startswith("cifar10/")
    ]
    validate_unique(selected, "CIFAR-10 accuracy results")
    grouped: dict[str, list[dict]] = defaultdict(list)
    for run in selected:
        grouped[run["model"].split("/", 1)[1]].append(run)
    summary = {}
    for model, model_runs in grouped.items():
        seeds = {int(run["seed"]) for run in model_runs}
        if seeds != {0, 1, 2}:
            raise RuntimeError(
                f"{model} must have exactly CIFAR seeds 0, 1, 2; found {sorted(seeds)}."
            )
        accuracy_mean, accuracy_std = mean_std(
            [float(run["metrics"]["test_accuracy"]) for run in model_runs]
        )
        nll_mean, nll_std = mean_std(
            [float(run["metrics"]["test_nll"]) for run in model_runs]
        )
        parameters = {int(run["parameters"]) for run in model_runs}
        if len(parameters) != 1:
            raise RuntimeError(f"Inconsistent parameter counts for {model}.")
        summary[model] = {
            "accuracy_mean": accuracy_mean,
            "accuracy_std": accuracy_std,
            "nll_mean": nll_mean,
            "nll_std": nll_std,
            "parameters": float(parameters.pop()),
        }
    return summary


def latency_metric(
    runs: list[dict],
    record_name: str,
    metric: str,
    expected_trials: int,
) -> tuple[float, float]:
    selected = [run for run in runs if run["model"] == record_name]
    trials = {int(run["seed"]) for run in selected}
    expected = set(range(expected_trials))
    if trials != expected or len(selected) != expected_trials:
        raise RuntimeError(
            f"{record_name} requires trials {sorted(expected)}; found {sorted(trials)}."
        )
    return mean_std([float(run["metrics"][metric]) for run in selected])


def build_rows(
    accuracy: dict[str, dict[str, float]],
    latency_runs: list[dict],
    expected_trials: int,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for model, values in sorted(accuracy.items()):
        b1_latency, b1_latency_std = latency_metric(
            latency_runs,
            f"eager/fp32/b1/{model}",
            "cuda_event_ms_p50",
            expected_trials,
        )
        b64_latency, b64_latency_std = latency_metric(
            latency_runs,
            f"eager/fp32/b64/{model}",
            "cuda_event_ms_p50",
            expected_trials,
        )
        throughput, throughput_std = latency_metric(
            latency_runs,
            f"eager/fp32/b64/{model}",
            "throughput_samples_per_second",
            expected_trials,
        )
        memory, memory_std = latency_metric(
            latency_runs,
            f"eager/fp32/b64/{model}",
            "peak_inference_memory_mb",
            expected_trials,
        )
        train_latency, train_latency_std = latency_metric(
            latency_runs,
            f"train/fp32/b64/{model}",
            "train_cuda_event_ms_p50",
            expected_trials,
        )
        rows.append({
            "model": model,
            "track": "eager",
            **values,
            "batch1_latency_ms": b1_latency,
            "batch1_latency_std": b1_latency_std,
            "batch64_latency_ms": b64_latency,
            "batch64_latency_std": b64_latency_std,
            "batch64_throughput": throughput,
            "batch64_throughput_std": throughput_std,
            "batch64_memory_mb": memory,
            "batch64_memory_std": memory_std,
            "train_step_ms": train_latency,
            "train_step_std": train_latency_std,
        })

    if DS_NAME in accuracy:
        values = accuracy[DS_NAME]
        b1_latency, b1_latency_std = latency_metric(
            latency_runs,
            f"fused_triton/fp32/b1/{FUSED_NAME}",
            "cuda_event_ms_p50",
            expected_trials,
        )
        b64_latency, b64_latency_std = latency_metric(
            latency_runs,
            f"fused_triton/fp32/b64/{FUSED_NAME}",
            "cuda_event_ms_p50",
            expected_trials,
        )
        throughput, throughput_std = latency_metric(
            latency_runs,
            f"fused_triton/fp32/b64/{FUSED_NAME}",
            "throughput_samples_per_second",
            expected_trials,
        )
        memory, memory_std = latency_metric(
            latency_runs,
            f"fused_triton/fp32/b64/{FUSED_NAME}",
            "peak_inference_memory_mb",
            expected_trials,
        )
        rows.append({
            "model": FUSED_NAME,
            "track": "fused_triton_inference_only",
            **values,
            "batch1_latency_ms": b1_latency,
            "batch1_latency_std": b1_latency_std,
            "batch64_latency_ms": b64_latency,
            "batch64_latency_std": b64_latency_std,
            "batch64_throughput": throughput,
            "batch64_throughput_std": throughput_std,
            "batch64_memory_mb": memory,
            "batch64_memory_std": memory_std,
            "train_step_ms": float("nan"),
            "train_step_std": float("nan"),
        })
    return rows


def efficiency_verdict(rows: list[dict]) -> dict:
    by_model = {str(row["model"]): row for row in rows}
    ds = by_model[DS_NAME]
    resnet = by_model[RESNET_NAME]
    fused = by_model.get(FUSED_NAME)
    ratio_b1 = float(ds["batch1_latency_ms"]) / float(resnet["batch1_latency_ms"])
    ratio_b64 = float(ds["batch64_latency_ms"]) / float(resnet["batch64_latency_ms"])
    memory_ratio = float(ds["batch64_memory_mb"]) / float(resnet["batch64_memory_mb"])
    parameter_efficient = (
        float(ds["accuracy_mean"]) > float(resnet["accuracy_mean"])
        and abs(float(ds["parameters"]) - float(resnet["parameters"]))
        / float(resnet["parameters"])
        <= 0.08
    )
    dominated_by = [
        str(row["model"])
        for row in rows
        if row["track"] == "eager"
        and row["model"] != DS_NAME
        and float(row["accuracy_mean"]) > float(ds["accuracy_mean"])
        and float(row["batch1_latency_ms"]) < float(ds["batch1_latency_ms"])
    ]
    if ratio_b1 <= 1.10 and ratio_b64 <= 1.10:
        runtime_classification = "latency-efficient"
    elif (ratio_b1 > 1.50 and ratio_b64 > 1.50) or dominated_by:
        runtime_classification = "runtime-inefficient"
    else:
        runtime_classification = "moderate-overhead"
    verdict = {
        "parameter_efficient_vs_resnet": parameter_efficient,
        "eager_runtime_classification": runtime_classification,
        "eager_latency_ratio_vs_resnet_batch1": ratio_b1,
        "eager_latency_ratio_vs_resnet_batch64": ratio_b64,
        "memory_efficient_vs_resnet": memory_ratio <= 1.10,
        "eager_memory_ratio_vs_resnet_batch64": memory_ratio,
        "eager_ds_dominated_by": dominated_by,
    }
    if fused is not None:
        verdict.update({
            "fused_latency_ratio_vs_resnet_batch1": (
                float(fused["batch1_latency_ms"])
                / float(resnet["batch1_latency_ms"])
            ),
            "fused_latency_ratio_vs_resnet_batch64": (
                float(fused["batch64_latency_ms"])
                / float(resnet["batch64_latency_ms"])
            ),
            "fused_is_inference_only": True,
        })
    return verdict


def make_pareto_plot(rows: list[dict], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for row in rows:
        marker = "*" if row["track"] != "eager" else "o"
        label = str(row["model"])
        axes[0].errorbar(
            row["batch1_latency_ms"],
            row["accuracy_mean"],
            xerr=row["batch1_latency_std"],
            yerr=row["accuracy_std"],
            marker=marker,
            linestyle="none",
            capsize=2,
            label=label,
        )
        axes[1].errorbar(
            row["batch64_throughput"],
            row["accuracy_mean"],
            xerr=row["batch64_throughput_std"],
            yerr=row["accuracy_std"],
            marker=marker,
            linestyle="none",
            capsize=2,
        )
        axes[2].errorbar(
            row["batch64_memory_mb"],
            row["accuracy_mean"],
            xerr=row["batch64_memory_std"],
            yerr=row["accuracy_std"],
            marker=marker,
            linestyle="none",
            capsize=2,
        )
    axes[0].set_xlabel("FP32 batch-1 CUDA-event latency (ms)")
    axes[1].set_xlabel("FP32 batch-64 throughput (samples/s)")
    axes[2].set_xlabel("FP32 batch-64 peak allocated memory (MB)")
    for axis in axes:
        axis.set_ylabel("CIFAR-10 test accuracy (%)")
        axis.grid(alpha=0.25)
    figure.legend(loc="outside lower center", ncol=3, fontsize=7)
    figure.tight_layout(rect=(0, 0.16, 1, 1))
    figure.savefig(output)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine CIFAR-10 accuracy and classifier efficiency results."
    )
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--accuracy-experiment", default="exp05_clean_color")
    parser.add_argument("--latency-experiment", default="exp11_cifar_efficiency")
    parser.add_argument("--expected-trials", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.results / args.latency_experiment / "report"
    output.mkdir(parents=True, exist_ok=True)

    latency_config = json.loads(
        (args.results / args.latency_experiment / "config.json").read_text(
            encoding="utf-8"
        )
    )
    if not latency_config.get("reportable", False):
        raise RuntimeError("Quick or synthetic latency results cannot be reported.")

    accuracy = accuracy_summary(
        load_runs(args.results / args.accuracy_experiment / "runs.jsonl")
    )
    latency_runs = load_runs(
        args.results / args.latency_experiment / "runs.jsonl"
    )
    validate_unique(latency_runs, "latency results")
    rows = build_rows(accuracy, latency_runs, args.expected_trials)
    verdict = efficiency_verdict(rows)

    with (output / "cifar_efficiency_table.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "cifar_efficiency_verdict.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    make_pareto_plot(rows, output / "cifar_accuracy_efficiency_pareto.pdf")
    print(json.dumps(verdict, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
