from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PAPER = {
    "01": ("exp01_static_shocks", [
        "--grid-size", "64", "--train-samples", "4000", "--test-samples", "800",
        "--epochs", "100", "--batch-size", "32",
    ]),
    "02": ("exp02_burgers_operator", [
        "--grid-x", "64", "--grid-t", "64", "--train-samples", "1200",
        "--test-samples", "240", "--epochs", "100", "--batch-size", "16",
    ]),
    "03": ("exp03_ds_ablation", [
        "--grid-x", "64", "--grid-t", "64", "--train-samples", "1200",
        "--test-samples", "240", "--epochs", "100", "--batch-size", "16",
    ]),
    "04": ("exp04_clean_grayscale", [
        "--epochs", "50", "--batch-size", "128",
    ]),
    "05": ("exp05_clean_color", [
        "--epochs", "50", "--batch-size", "128", "--save-checkpoints",
    ]),
    "06": ("exp06_clean_sample_efficiency", [
        "--epochs", "75", "--batch-size", "128",
        "--fractions", "0.10", "0.25", "0.50", "1.00",
    ]),
    "07": ("exp07_architecture_loss_factorial", [
        "--grid-x", "64", "--grid-t", "64", "--train-samples", "1200",
        "--test-samples", "240", "--epochs", "100", "--batch-size", "16",
    ]),
    "08": ("exp08_clean_parameter_scaling", [
        "--epochs", "75", "--batch-size", "128",
        "--parameter-budgets", "25000", "50000", "100000",
    ]),
    "09": ("exp09_clean_ds_causal", [
        "--epochs", "75", "--batch-size", "128",
    ]),
    "10": ("exp10_efficiency", [
        "--resolutions", "32", "64", "128",
        "--repeats", "100", "--warmup", "20", "--batch-size", "8",
    ]),
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the clean-accuracy-focused DS-Net paper suite."
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="results_paper")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--target-params", type=int, default=50_000)
    parser.add_argument("--param-tolerance", type=float, default=0.08)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--only", nargs="+", choices=sorted(PAPER), default=None)
    args = parser.parse_args()
    selected = args.only or list(PAPER)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    for position, key in enumerate(selected, start=1):
        module, experiment_args = PAPER[key]
        command = [
            sys.executable,
            "-u",
            "-m",
            f"experiments_paper.{module}",
            "--device",
            args.device,
            "--output-dir",
            str(output),
            "--data-dir",
            args.data_dir,
            "--seeds",
            *map(str, args.seeds),
            "--target-params",
            str(args.target_params),
            "--param-tolerance",
            str(args.param_tolerance),
            "--num-workers",
            str(args.num_workers),
            "--resume",
            *experiment_args,
        ]
        print("\n" + "=" * 100, flush=True)
        print(
            f"RUNNING PAPER EXPERIMENT {key} ({position}/{len(selected)}): {module}",
            flush=True,
        )
        print(" ".join(command), flush=True)
        print("=" * 100, flush=True)
        subprocess.run(command, check=True, env=environment)
    print(f"\nAll selected experiments completed. Results: {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
