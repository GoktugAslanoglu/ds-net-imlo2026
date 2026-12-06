from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def exact_sign_flip_pvalue(differences: np.ndarray) -> float:
    observed = abs(float(differences.mean()))
    null_statistics = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(differences)):
        null_statistics.append(abs(float((differences * np.asarray(signs)).mean())))
    return float(np.mean(np.asarray(null_statistics) >= observed - 1e-15))


def holm_adjust(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (len(pvalues) - rank) * pvalues[index]
        running = max(running, candidate)
        adjusted[index] = min(running, 1.0)
    return adjusted.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired exact tests across common initialization seeds.")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--metric", required=True)
    parser.add_argument(
        "--model-prefix",
        default=None,
        help="Optional dataset/context prefix, for example 'fashion_mnist/'.",
    )
    parser.add_argument("--higher-is-better", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = [
        json.loads(line)
        for line in args.runs.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.model_prefix is not None:
        runs = [
            run for run in runs if run["model"].startswith(args.model_prefix)
        ]
    by_model = {}
    for run in runs:
        by_model.setdefault(run["model"], {})[run["seed"]] = run["metrics"][args.metric]
    if args.reference not in by_model:
        raise KeyError(f"Reference model not found: {args.reference}")
    rows = []
    raw_pvalues = []
    for model in sorted(by_model):
        if model == args.reference:
            continue
        common = sorted(set(by_model[args.reference]) & set(by_model[model]))
        reference = np.asarray([by_model[args.reference][seed] for seed in common])
        baseline = np.asarray([by_model[model][seed] for seed in common])
        improvement = reference - baseline if args.higher_is_better else baseline - reference
        pvalue = exact_sign_flip_pvalue(improvement)
        raw_pvalues.append(pvalue)
        rows.append({
            "reference": args.reference,
            "baseline": model,
            "metric": args.metric,
            "common_seeds": len(common),
            "mean_reference": float(reference.mean()),
            "mean_baseline": float(baseline.mean()),
            "mean_improvement": float(improvement.mean()),
            "cohen_dz": float(improvement.mean() / improvement.std(ddof=1)) if improvement.std(ddof=1) > 0 else 0.0,
            "exact_p": pvalue,
        })
    for row, adjusted in zip(rows, holm_adjust(raw_pvalues)):
        row["holm_p"] = adjusted
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
