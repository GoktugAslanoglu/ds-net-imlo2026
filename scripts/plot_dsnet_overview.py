"""Plot DS-Net Burgers PDE accuracy and NVIDIA L4 GPU latency summary."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_burgers(csv_path: Path):
    data = defaultdict(dict)
    with csv_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data[row["model"]][row["metric"]] = (float(row["mean"]), float(row["sample_std"]))
    return data


def load_latency(jsonl_path: Path):
    groups = defaultdict(list)
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "cuda_event_ms_p50" in row["metrics"]:
            groups[row["model"]].append(float(row["metrics"]["cuda_event_ms_p50"]))
    return {
        k: (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0.0)
        for k, v in groups.items()
    }


def main():
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=repo_root / "results" / "benchmarks",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "runs" / "dsnet_overview.png",
    )
    args = parser.parse_args()

    burgers = load_burgers(args.benchmarks_dir / "exp02_burgers_operator.csv")
    latency = load_latency(args.benchmarks_dir / "fashion_latency" / "runs.jsonl")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.35), layout="constrained")

    # Panel (a): Burgers PDE ID vs OOD MSE
    pde_models = [
        ("FNO-2D", "FNO-2D"),
        ("Spatial DS-Net (Ours)", "DS-Net\n(Ours)"),
        ("ConvGRU (Recurrent)", "ConvGRU"),
        ("Dilated ResNet-2D", "Dilated\nResNet"),
        ("ResNet-2D (Baseline)", "ResNet"),
        ("Plain ConvNet (No Skip)", "Plain\nConvNet"),
        ("SIREN", "SIREN"),
    ]
    x = np.arange(len(pde_models))
    w = 0.36
    id_means = [burgers[k]["id_mse"][0] for k, _ in pde_models]
    id_sds = [burgers[k]["id_mse"][1] for k, _ in pde_models]
    ood_means = [burgers[k]["ood_mse"][0] for k, _ in pde_models]
    ood_sds = [burgers[k]["ood_mse"][1] for k, _ in pde_models]

    colors_id = ["#b84865" if "DS-Net" in k else "#3d6b99" for k, _ in pde_models]
    colors_ood = ["#e08ea2" if "DS-Net" in k else "#9ec2e6" for k, _ in pde_models]

    ax1.bar(x - w / 2, id_means, w, yerr=id_sds, color=colors_id, capsize=2, zorder=3, label="ID MSE")
    ax1.bar(x + w / 2, ood_means, w, yerr=ood_sds, color=colors_ood, capsize=2, zorder=3, label="Low-visc. OOD MSE")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-4, 0.3)
    ax1.set_xticks(x, [lbl for _, lbl in pde_models], fontsize=7.5)
    ax1.set_ylabel("Mean squared error (log scale)", fontsize=8.5)
    ax1.set_title("(a) 64x64 Viscous Burgers PDE (~50k params)", fontsize=9, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.legend(fontsize=7.5, frameon=False, loc="upper left")

    # Panel (b): NVIDIA L4 FP32 Latency
    lat_models = [
        ("Plain ConvNet (No Skip)", "eager", "Plain\nConvNet"),
        ("ResNet-2D (Baseline)", "eager", "ResNet"),
        ("ConvNeXt Lite", "eager", "ConvNeXt"),
        ("Spatial DS-Net (Ours)", "eager", "DS-Net\n(Eager)"),
        ("Spatial DS-Net (Fused Triton)", "fused_triton", "DS-Net\n(Triton)"),
    ]
    x2 = np.arange(len(lat_models))
    b1_means = [latency[f"{mode}/fp32/b1/{name}"][0] for name, mode, _ in lat_models]
    b1_sds = [latency[f"{mode}/fp32/b1/{name}"][1] for name, mode, _ in lat_models]
    b64_means = [latency[f"{mode}/fp32/b64/{name}"][0] for name, mode, _ in lat_models]
    b64_sds = [latency[f"{mode}/fp32/b64/{name}"][1] for name, mode, _ in lat_models]

    c_b1 = ["#008472" if mode == "fused_triton" else ("#b84865" if "DS-Net" in name else "#54708a") for name, mode, _ in lat_models]
    c_b64 = ["#6cc4b8" if mode == "fused_triton" else ("#e08ea2" if "DS-Net" in name else "#a3b8cc") for name, mode, _ in lat_models]

    ax2.bar(x2 - w / 2, b1_means, w, yerr=b1_sds, color=c_b1, capsize=2, zorder=3, label="Batch 1")
    ax2.bar(x2 + w / 2, b64_means, w, yerr=b64_sds, color=c_b64, capsize=2, zorder=3, label="Batch 64")
    ax2.set_ylim(0, 5.2)
    ax2.set_xticks(x2, [lbl for _, _, lbl in lat_models], fontsize=7.5)
    ax2.set_ylabel("Median forward latency (ms)", fontsize=8.5)
    ax2.set_title("(b) NVIDIA L4 FP32 Latency (Fashion-MNIST)", fontsize=9, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(fontsize=7.5, frameon=False, loc="upper left")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=225)


if __name__ == "__main__":
    main()
