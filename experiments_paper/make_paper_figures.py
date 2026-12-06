from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_runs(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def grouped(runs: list[dict], metric: str) -> dict[str, tuple[float, float]]:
    values: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        values[run["model"]].append(float(run["metrics"][metric]))
    return {
        name: (
            float(np.mean(group)),
            float(np.std(group, ddof=1)) if len(group) > 1 else 0.0,
        )
        for name, group in values.items()
    }


def burgers_pareto(results: Path, output: Path) -> None:
    runs = load_runs(results / "exp02_burgers_operator" / "runs.jsonl")
    models = sorted({run["model"] for run in runs})
    plt.figure(figsize=(6.7, 4.6))
    for model in models:
        selected = [run for run in runs if run["model"] == model]
        x = np.mean([run["metrics"]["id_mse"] for run in selected])
        y = np.mean([run["metrics"]["id_sample_linf_q99"] for run in selected])
        plt.scatter(x, y, s=55)
        plt.annotate(model, (x, y), fontsize=6.5, xytext=(3, 3), textcoords="offset points")
    plt.xlabel("MSE")
    plt.ylabel("99th-percentile per-sample $L_\\infty$")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output / "burgers_pareto.pdf")
    plt.close()


def clean_accuracy(results: Path, output: Path) -> None:
    runs = (
        load_runs(results / "exp04_clean_grayscale" / "runs.jsonl")
        + load_runs(results / "exp05_clean_color" / "runs.jsonl")
    )
    datasets = ("mnist", "fashion_mnist", "usps", "svhn", "cifar10")
    models = sorted({run["model"].split("/", 1)[1] for run in runs})
    x = np.arange(len(datasets))
    width = 0.82 / len(models)
    plt.figure(figsize=(10.2, 4.8))
    for index, model in enumerate(models):
        means, errors = [], []
        for dataset in datasets:
            key = f"{dataset}/{model}"
            values = [
                run["metrics"]["test_accuracy"] for run in runs if run["model"] == key
            ]
            means.append(np.mean(values))
            errors.append(np.std(values, ddof=1))
        plt.bar(
            x + (index - (len(models) - 1) / 2) * width,
            means,
            width,
            yerr=errors,
            capsize=2,
            label=model,
        )
    plt.xticks(x, datasets)
    plt.ylabel("Clean test accuracy (%)")
    plt.legend(fontsize=6.5, ncol=3)
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(output / "clean_accuracy_five_datasets.pdf")
    plt.close()


def curve_figure(
    runs: list[dict],
    x_metric: str,
    output_path: Path,
    x_label: str,
) -> None:
    datasets = sorted({run["model"].split("/", 1)[0] for run in runs})
    figure, axes = plt.subplots(1, len(datasets), figsize=(5.2 * len(datasets), 4.2))
    axes = np.atleast_1d(axes)
    for axis, dataset in zip(axes, datasets):
        selected_dataset = [
            run for run in runs if run["model"].startswith(f"{dataset}/")
        ]
        models = sorted({run["model"].rsplit("/", 1)[1] for run in selected_dataset})
        for model in models:
            selected = [
                run for run in selected_dataset if run["model"].endswith(f"/{model}")
            ]
            x_values = sorted({run["metrics"][x_metric] for run in selected})
            means = [
                np.mean([
                    run["metrics"]["test_accuracy"]
                    for run in selected
                    if run["metrics"][x_metric] == value
                ])
                for value in x_values
            ]
            axis.plot(x_values, means, marker="o", label=model)
        axis.set_title(dataset)
        axis.set_xlabel(x_label)
        axis.set_ylabel("Clean test accuracy (%)")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def efficiency(results: Path, output: Path) -> None:
    runs = load_runs(results / "exp10_efficiency" / "runs.jsonl")
    selected_names = (
        "r64/ResNet-2D (Baseline)",
        "r64/FNO-2D",
        "r64/Spatial DS-Net (Ours)",
        "r64/Spatial DS-Net (Fused Triton)",
    )
    values = grouped(
        [run for run in runs if run["model"] in selected_names],
        "forward_ms_median",
    )
    labels = [name.split("/", 1)[1] for name in selected_names if name in values]
    means = [values[name][0] for name in selected_names if name in values]
    errors = [values[name][1] for name in selected_names if name in values]
    plt.figure(figsize=(7.2, 4.3))
    plt.bar(labels, means, yerr=errors, capsize=3)
    plt.ylabel("Median forward latency (ms), batch=8")
    plt.xticks(rotation=18, ha="right")
    plt.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(output / "latency_fused_r64.pdf")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results_paper"))
    parser.add_argument("--output", type=Path, default=Path("paper/figures_paper"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    burgers_pareto(args.results, args.output)
    clean_accuracy(args.results, args.output)
    curve_figure(
        load_runs(args.results / "exp06_clean_sample_efficiency" / "runs.jsonl"),
        "train_examples",
        args.output / "clean_sample_efficiency.pdf",
        "Training examples",
    )
    curve_figure(
        load_runs(args.results / "exp08_clean_parameter_scaling" / "runs.jsonl"),
        "target_parameter_budget",
        args.output / "clean_parameter_scaling.pdf",
        "Target trainable parameters",
    )
    efficiency(args.results, args.output)


if __name__ == "__main__":
    main()
