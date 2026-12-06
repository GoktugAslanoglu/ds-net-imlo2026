from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_SEEDS = (0, 1, 2)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def log(message: str) -> None:
    print(message, flush=True)


def make_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def default_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def smooth_max(values: torch.Tensor, beta: float = 20.0, dim: int = -1) -> torch.Tensor:
    return torch.logsumexp(beta * values, dim=dim) / beta


def regression_hybrid_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 0.35,
    beta: float = 20.0,
) -> torch.Tensor:
    per_sample = (prediction - target).abs().flatten(1)
    return F.mse_loss(prediction, target) + gamma * smooth_max(per_sample, beta).mean()


def classification_hybrid_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 0.25,
    beta: float = 10.0,
) -> torch.Tensor:
    losses = F.cross_entropy(logits, target, reduction="none")
    return losses.mean() + gamma * smooth_max(losses.unsqueeze(0), beta, dim=1).mean()


def parameter_count(model: torch.nn.Module) -> int:
    return sum(
        p.numel() * (2 if p.is_complex() else 1)
        for p in model.parameters()
        if p.requires_grad
    )


def quantile(values: np.ndarray, q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def cvar(values: np.ndarray, alpha: float = 0.95) -> float:
    array = np.sort(np.asarray(values, dtype=np.float64))
    start = min(int(math.floor(alpha * len(array))), len(array) - 1)
    return float(array[start:].mean())


def bootstrap_ci(
    values: Iterable[float],
    confidence: float = 0.95,
    repeats: int = 2000,
    seed: int = 12345,
) -> tuple[float, float]:
    array = np.asarray(list(values), dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(repeats, dtype=np.float64)
    for i in range(repeats):
        means[i] = rng.choice(array, size=len(array), replace=True).mean()
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(means, tail)), float(np.quantile(means, 1.0 - tail))


@dataclass
class RunRecord:
    experiment: str
    model: str
    seed: int
    parameters: int
    train_seconds: float
    metrics: dict[str, float]


class ResultWriter:
    def __init__(
        self,
        output_dir: str | Path,
        experiment: str,
        config: dict,
        resume_keys: Iterable[str] | None = None,
    ):
        self.output_dir = Path(output_dir) / experiment
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.records: list[RunRecord] = []
        runs_path = self.output_dir / "runs.jsonl"
        config_path = self.output_dir / "config.json"
        if config.get("resume") and runs_path.exists():
            if resume_keys is not None and config_path.exists():
                previous = json.loads(config_path.read_text(encoding="utf-8"))
                mismatches = {
                    key: (previous.get(key), config.get(key))
                    for key in resume_keys
                    if previous.get(key) != config.get(key)
                }
                if mismatches:
                    details = ", ".join(
                        f"{key}: {old}r {new}!r"
                        for key, (old, new) in mismatches.items()
                    )
                    raise RuntimeError(
                        f"Incompatible --resume configuration for {experiment}: {details}"
                    )
            for line in runs_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.records.append(RunRecord(**json.loads(line)))
            completed_keys = [(record.model, record.seed) for record in self.records]
            if len(completed_keys) != len(set(completed_keys)):
                raise RuntimeError(f"Duplicate run records found in {runs_path}.")
            log(f"[resume] loaded {len(self.records)} completed runs for {experiment}")
        else:
            runs_path.write_text("", encoding="utf-8")
        config_path.write_text(
            json.dumps(config, indent=2, sort_keys=True), encoding="utf-8"
        )

    def has(self, model: str, seed: int) -> bool:
        return any(record.model == model and record.seed == seed for record in self.records)

    def add(self, record: RunRecord) -> None:
        if self.has(record.model, record.seed):
            raise RuntimeError(
                f"Duplicate run record: model={record.model!r}, seed={record.seed}."
            )
        self.records.append(record)
        with (self.output_dir / "runs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        compact_metrics = ", ".join(
            f"{key}={value:.5g}" for key, value in list(record.metrics.items())[:4]
        )
        log(
            f"[completed] experiment={record.experiment} model={record.model} "
            f"seed={record.seed} seconds={record.train_seconds:.1f} {compact_metrics}"
        )

    def summarize(self) -> dict[str, dict[str, dict[str, float]]]:
        summary: dict[str, dict[str, dict[str, float]]] = {}
        models = sorted({record.model for record in self.records})
        for model in models:
            selected = [record for record in self.records if record.model == model]
            metric_names = sorted({key for record in selected for key in record.metrics})
            summary[model] = {}
            for metric in metric_names:
                values = np.asarray([r.metrics[metric] for r in selected], dtype=np.float64)
                lo, hi = bootstrap_ci(values, repeats=1000)
                summary[model][metric] = {
                    "mean": float(values.mean()),
                    "sample_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        rows = []
        for model, metrics in summary.items():
            for metric, values in metrics.items():
                rows.append({"model": model, "metric": metric, **values})
        with (self.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return summary


class Timer:
    def __enter__(self) -> "Timer":
        self.started = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.seconds = time.perf_counter() - self.started


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", default="results_paper")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--target-params", type=int, default=50_000)
    parser.add_argument("--param-tolerance", type=float, default=0.08)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Small smoke-test configuration.")
