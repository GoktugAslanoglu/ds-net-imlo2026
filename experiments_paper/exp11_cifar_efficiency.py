from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .budget import budgeted_vision_model
from .checkpoints import classifier_checkpoint_path, load_classifier_checkpoint
from .core import ResultWriter, RunRecord, parameter_count, seed_everything
from .fused_ds_triton import inject_fused_ds, triton_available
from .models_vision import VISION_MODELS


EXPERIMENT = os.environ.get("DSNET_LATENCY_EXPERIMENT", "exp11_cifar_efficiency")
DATASET = os.environ.get("DSNET_LATENCY_DATASET", "cifar10")
IN_CHANNELS = int(os.environ.get("DSNET_LATENCY_IN_CHANNELS", "3"))
CLASSES = int(os.environ.get("DSNET_LATENCY_CLASSES", "10"))
IMAGE_SIZE = int(os.environ.get("DSNET_LATENCY_IMAGE_SIZE", "32"))
DEFAULT_CHECKPOINT_EXPERIMENT = os.environ.get(
    "DSNET_CHECKPOINT_EXPERIMENT", "exp05_clean_color"
)
FUSED_SOURCE_NAME = "Spatial DS-Net (Ours)"
FUSED_DISPLAY_NAME = "Spatial DS-Net (Fused Triton)"
PROFILE_MODELS = (
    "Spatial DS-Net (Ours)",
    "ResNet-2D (Baseline)",
    "ConvNeXt Lite",
)
FP32_TOLERANCE = (3e-4, 3e-4)
FP16_TOLERANCE = (5e-3, 5e-3)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    if precision != "fp16":
        raise ValueError(f"Unknown precision: {precision}")
    if device.type != "cuda":
        raise ValueError("FP16 benchmarking requires CUDA.")
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def _percentiles(values: Iterable[float], prefix: str) -> dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    if not len(array) or not np.isfinite(array).all() or np.any(array <= 0):
        raise RuntimeError(f"Invalid or incomplete timing samples for {prefix}.")
    return {
        f"{prefix}_p50": float(np.quantile(array, 0.50)),
        f"{prefix}_p90": float(np.quantile(array, 0.90)),
        f"{prefix}_p99": float(np.quantile(array, 0.99)),
    }


def _timed_inference(
    model: torch.nn.Module,
    sample: torch.Tensor,
    precision: str,
    warmup: int,
    repeats: int,
) -> dict[str, float]:
    if warmup <= 0 or repeats <= 0:
        raise ValueError("Warmup and repeats must both be positive.")
    model.eval()
    device = sample.device
    event_times: list[float] = []
    wall_times: list[float] = []
    with torch.inference_mode(), autocast_context(device, precision):
        for _ in range(warmup):
            model(sample)
        synchronize(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(repeats):
            start_event = (
                torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
            )
            end_event = (
                torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
            )
            synchronize(device)
            if start_event is not None:
                start_event.record()
            started = time.perf_counter()
            output = model(sample)
            if end_event is not None:
                end_event.record()
            synchronize(device)
            wall_times.append(1_000 * (time.perf_counter() - started))
            if start_event is not None and end_event is not None:
                event_times.append(float(start_event.elapsed_time(end_event)))
            if not torch.isfinite(output).all():
                raise RuntimeError("Non-finite classifier output during inference timing.")
    metrics = _percentiles(wall_times, "wall_ms")
    if event_times:
        metrics.update(_percentiles(event_times, "cuda_event_ms"))
        reference_ms = metrics["cuda_event_ms_p50"]
    else:
        reference_ms = metrics["wall_ms_p50"]
    metrics["throughput_samples_per_second"] = (
        sample.shape[0] / (reference_ms / 1_000)
    )
    if device.type == "cuda":
        metrics["peak_inference_memory_mb"] = (
            torch.cuda.max_memory_allocated(device) / 2**20
        )
    metrics["timed_iterations"] = float(repeats)
    metrics["warmup_iterations"] = float(warmup)
    return metrics


def _make_grad_scaler(enabled: bool):
    if not enabled:
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=True)


def _timed_training(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    precision: str,
    warmup: int,
    repeats: int,
) -> dict[str, float]:
    if warmup <= 0 or repeats <= 0:
        raise ValueError("Training warmup and repeats must both be positive.")
    device = inputs.device
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1.5e-3, weight_decay=1e-4
    )
    scaler = _make_grad_scaler(precision == "fp16")

    def step() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, precision):
            loss = F.cross_entropy(
                model(inputs), targets, label_smoothing=0.05
            )
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        return loss

    for _ in range(warmup):
        loss = step()
    synchronize(device)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss during training warmup.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    event_times: list[float] = []
    wall_times: list[float] = []
    for _ in range(repeats):
        start_event = (
            torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        )
        end_event = (
            torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        )
        synchronize(device)
        if start_event is not None:
            start_event.record()
        started = time.perf_counter()
        loss = step()
        if end_event is not None:
            end_event.record()
        synchronize(device)
        wall_times.append(1_000 * (time.perf_counter() - started))
        if start_event is not None and end_event is not None:
            event_times.append(float(start_event.elapsed_time(end_event)))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss during training timing.")

    metrics = _percentiles(wall_times, "train_wall_ms")
    if event_times:
        metrics.update(_percentiles(event_times, "train_cuda_event_ms"))
    if device.type == "cuda":
        metrics["peak_training_memory_mb"] = (
            torch.cuda.max_memory_allocated(device) / 2**20
        )
    metrics["training_timed_iterations"] = float(repeats)
    metrics["training_warmup_iterations"] = float(warmup)
    metrics["final_training_loss"] = float(loss.detach())
    return metrics


def validate_fused_classifier(
    eager: torch.nn.Module,
    fused: torch.nn.Module,
    sample: torch.Tensor,
    precision: str,
) -> dict[str, float]:
    eager.eval()
    fused.eval()
    with torch.inference_mode(), autocast_context(sample.device, precision):
        expected = eager(sample)
        actual = fused(sample)
    rtol, atol = FP32_TOLERANCE if precision == "fp32" else FP16_TOLERANCE
    maximum_error = float((expected - actual).abs().max())
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    predictions_equal = bool(torch.equal(actual.argmax(1), expected.argmax(1)))
    if not predictions_equal:
        raise AssertionError(
            f"Fused {precision} classifier changed at least one top-1 prediction."
        )
    return {
        "eager_agreement_max_abs": maximum_error,
        "eager_agreement_rtol": rtol,
        "eager_agreement_atol": atol,
        "top1_predictions_equal": 1.0,
    }


def _run_nvidia_smi(query: str) -> list[str]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--query-{query.split(':', 1)[0]}={query.split(':', 1)[1]}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def active_compute_processes() -> list[dict[str, str]]:
    rows = _run_nvidia_smi(
        "compute-apps:pid,process_name,used_gpu_memory"
    )
    processes = []
    for row in rows:
        fields = [field.strip() for field in row.split(",", 2)]
        if len(fields) == 3:
            processes.append(
                {"pid": fields[0], "process_name": fields[1], "used_memory_mb": fields[2]}
            )
    return processes


def assert_no_foreign_gpu_processes(allow: bool) -> None:
    if allow:
        return
    foreign = [
        process
        for process in active_compute_processes()
        if process["pid"].isdigit() and int(process["pid"]) != os.getpid()
    ]
    if foreign:
        raise RuntimeError(
            "Foreign GPU compute processes detected; rerun on a dedicated GPU or "
            f"pass --allow-concurrent-gpu-processes: {foreign}"
        )


def collect_environment(device: torch.device) -> dict:
    try:
        triton_version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        triton_version = None
    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "torchvision": None,
        "cuda_runtime": torch.version.cuda,
        "cudnn": (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        ),
        "triton": triton_version,
        "device": str(device),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "tf32_matmul": (
            torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else None
        ),
        "tf32_cudnn": (
            torch.backends.cudnn.allow_tf32 if device.type == "cuda" else None
        ),
        "active_compute_processes": active_compute_processes(),
        "nvidia_smi_gpu": _run_nvidia_smi(
            "gpu:name,uuid,driver_version,pstate,temperature.gpu,"
            "clocks.current.sm,clocks.current.memory,power.draw,power.limit,memory.total"
        ),
    }
    try:
        environment["torchvision"] = importlib.metadata.version("torchvision")
    except importlib.metadata.PackageNotFoundError:
        pass
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        environment.update(
            {
                "gpu_name": properties.name,
                "gpu_capability": list(torch.cuda.get_device_capability(device)),
                "gpu_total_memory_mb": properties.total_memory / 2**20,
            }
        )
    return environment


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")


def profile_classifier(
    model: torch.nn.Module,
    sample: torch.Tensor,
    model_name: str,
    output_dir: Path,
    warmup: int,
    steps: int,
) -> None:
    if steps <= 0:
        return
    model.eval()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if sample.device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.inference_mode():
        for _ in range(warmup):
            model(sample)
        synchronize(sample.device)
        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
        ) as profiler:
            for _ in range(steps):
                model(sample)
        synchronize(sample.device)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_name(model_name)
    sort_key = (
        "self_cuda_time_total" if sample.device.type == "cuda" else "self_cpu_time_total"
    )
    table = profiler.key_averages().table(sort_by=sort_key, row_limit=100)
    (output_dir / f"{stem}.txt").write_text(table, encoding="utf-8")
    profiler.export_chrome_trace(str(output_dir / f"{stem}.json"))


def verify_checkpoint_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    expected: dict,
) -> dict[str, float]:
    from .train_eval import evaluate_classifier

    measured = evaluate_classifier(model, loader, device)
    for key, expected_value in expected.items():
        if key not in measured:
            continue
        if not math.isclose(
            measured[key],
            float(expected_value),
            rel_tol=2e-5,
            abs_tol=2e-5,
        ):
            raise AssertionError(
                f"Checkpoint metric mismatch for {key}: "
                f"saved={expected_value}, measured={measured[key]}"
            )
    return measured


def build_model(
    model_name: str,
    target_params: int,
    param_tolerance: float,
    checkpoint_root: Path,
    checkpoint_experiment: str,
    checkpoint_seed: int,
    allow_random_weights: bool,
) -> tuple[torch.nn.Module, dict]:
    model = budgeted_vision_model(
        model_name,
        target_params,
        param_tolerance,
        in_ch=IN_CHANNELS,
        classes=CLASSES,
        image_size=IMAGE_SIZE,
    )
    checkpoint = classifier_checkpoint_path(
        checkpoint_root,
        checkpoint_experiment,
        DATASET,
        model_name,
        checkpoint_seed,
    )
    if checkpoint.exists():
        metadata = load_classifier_checkpoint(checkpoint, model)
        for key, expected in {
            "dataset": DATASET,
            "model": model_name,
            "seed": checkpoint_seed,
            "in_channels": IN_CHANNELS,
            "classes": CLASSES,
            "image_size": IMAGE_SIZE,
            "parameters": parameter_count(model),
        }.items():
            if metadata.get(key) != expected:
                raise RuntimeError(
                    f"Checkpoint metadata mismatch for {key}: "
                    f"{metadata.get(key)!r} != {expected!r}"
                )
        return model, metadata
    if allow_random_weights:
        return model, {"metrics": {}, "checkpoint_loaded": False}
    raise FileNotFoundError(
        f"Missing classifier checkpoint: {checkpoint}. "
        f"Train {checkpoint_experiment} on {DATASET} with "
        "--save-checkpoints first."
    )


def load_cifar_batches(args, device: torch.device):
    if args.synthetic_data:
        if not args.quick:
            raise ValueError("--synthetic-data is permitted only with --quick.")
        size = max(max(args.batch_sizes), args.train_batch_size)
        generator = torch.Generator().manual_seed(12345)
        inputs = torch.randn(
            size,
            IN_CHANNELS,
            IMAGE_SIZE,
            IMAGE_SIZE,
            generator=generator,
        )
        targets = torch.randint(0, CLASSES, (size,), generator=generator)
        return inputs.to(device), targets.to(device), None

    from .clean_vision import load_clean_dataset

    data = load_clean_dataset(DATASET, args.data_dir)
    size = max(max(args.batch_sizes), args.train_batch_size)
    loader = DataLoader(
        data.test,
        batch_size=size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    inputs, targets = next(iter(loader))
    verification_loader = DataLoader(
        data.test,
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    return (
        inputs.to(device, non_blocking=True),
        targets.to(device, non_blocking=True),
        verification_loader,
    )


def run_trial(args) -> None:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if "fp16" in args.precisions and device.type != "cuda":
        raise ValueError("FP16 benchmarking requires CUDA.")
    if (
        device.type == "cuda"
        and not args.disable_fused
        and not triton_available()
    ):
        raise RuntimeError(
            "Triton is unavailable; install triton or pass --disable-fused."
        )
    seed_everything(args.checkpoint_seed)
    inputs, targets, verification_loader = load_cifar_batches(args, device)
    synchronize(device)
    assert_no_foreign_gpu_processes(args.allow_concurrent_gpu_processes)

    output_dir = Path(args.output_dir) / EXPERIMENT
    output_dir.mkdir(parents=True, exist_ok=True)
    environment = collect_environment(device)
    environment["trial_index"] = args.trial_index
    environment["dataset"] = DATASET
    environment["reportable"] = not args.quick
    (output_dir / f"environment_trial_{args.trial_index}.json").write_text(
        json.dumps(environment, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    writer_config = {
        **vars(args),
        "dataset": DATASET,
        "in_channels": IN_CHANNELS,
        "classes": CLASSES,
        "image_size": IMAGE_SIZE,
        "trial_index": None,
        "reportable": not args.quick,
    }
    writer = ResultWriter(
        args.output_dir,
        EXPERIMENT,
        writer_config,
        resume_keys=(
            "models",
            "dataset",
            "in_channels",
            "classes",
            "image_size",
            "batch_sizes",
            "precisions",
            "warmup",
            "repeats",
            "train_batch_size",
            "train_warmup",
            "train_repeats",
            "checkpoint_results",
            "checkpoint_seed",
            "checkpoint_experiment",
            "target_params",
            "param_tolerance",
            "disable_fused",
            "skip_training",
            "skip_checkpoint_verification",
            "allow_random_weights",
            "synthetic_data",
            "data_dir",
            "profile_models",
            "profile_warmup",
            "profile_steps",
            "trials",
            "reportable",
        ),
    )
    checkpoint_root = Path(args.checkpoint_results or args.output_dir)
    profile_inputs = inputs[: args.train_batch_size]
    offset = args.trial_index % len(args.models)
    trial_models = args.models[offset:] + args.models[:offset]

    for model_name in trial_models:
        base_model, metadata = build_model(
            model_name,
            args.target_params,
            args.param_tolerance,
            checkpoint_root,
            args.checkpoint_experiment,
            args.checkpoint_seed,
            args.allow_random_weights,
        )
        base_model = base_model.to(device)
        checkpoint_metrics = metadata.get("metrics", {})
        if (
            args.trial_index == 0
            and verification_loader is not None
            and not args.skip_checkpoint_verification
        ):
            measured = verify_checkpoint_metrics(
                base_model, verification_loader, device, checkpoint_metrics
            )
            checkpoint_accuracy = measured["test_accuracy"]
        else:
            checkpoint_accuracy = float(
                checkpoint_metrics.get("test_accuracy", float("nan"))
            )

        for precision in args.precisions:
            for batch_size in args.batch_sizes:
                record_name = f"eager/{precision}/b{batch_size}/{model_name}"
                if not writer.has(record_name, args.trial_index):
                    metrics = _timed_inference(
                        base_model,
                        inputs[:batch_size],
                        precision,
                        args.warmup,
                        args.repeats,
                    )
                    metrics["checkpoint_test_accuracy"] = checkpoint_accuracy
                    metrics["checkpoint_loaded"] = float(
                        metadata.get("checkpoint_loaded", True)
                    )
                    writer.add(RunRecord(
                        EXPERIMENT,
                        record_name,
                        args.trial_index,
                        parameter_count(base_model),
                        0.0,
                        metrics,
                    ))

            if not args.skip_training:
                record_name = (
                    f"train/{precision}/b{args.train_batch_size}/{model_name}"
                )
                if not writer.has(record_name, args.trial_index):
                    training_model = copy.deepcopy(base_model).to(device)
                    if device.type == "cuda":
                        base_model = base_model.cpu()
                        torch.cuda.empty_cache()
                    metrics = _timed_training(
                        training_model,
                        inputs[: args.train_batch_size],
                        targets[: args.train_batch_size],
                        precision,
                        args.train_warmup,
                        args.train_repeats,
                    )
                    writer.add(RunRecord(
                        EXPERIMENT,
                        record_name,
                        args.trial_index,
                        parameter_count(training_model),
                        0.0,
                        metrics,
                    ))
                    del training_model
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        base_model = base_model.to(device)

        if (
            args.trial_index == 0
            and not args.skip_profiling
            and model_name in args.profile_models
        ):
            profile_classifier(
                base_model,
                profile_inputs,
                model_name,
                output_dir / "profiles",
                args.profile_warmup,
                args.profile_steps,
            )

        if (
            model_name == FUSED_SOURCE_NAME
            and not args.disable_fused
            and device.type == "cuda"
        ):
            fused_model = inject_fused_ds(copy.deepcopy(base_model)).eval()
            agreements = {
                precision: validate_fused_classifier(
                    base_model,
                    fused_model,
                    inputs[: max(args.batch_sizes)],
                    precision,
                )
                for precision in args.precisions
            }
            base_model = base_model.cpu()
            torch.cuda.empty_cache()
            for precision in args.precisions:
                for batch_size in args.batch_sizes:
                    record_name = (
                        f"fused_triton/{precision}/b{batch_size}/{FUSED_DISPLAY_NAME}"
                    )
                    if writer.has(record_name, args.trial_index):
                        continue
                    metrics = _timed_inference(
                        fused_model,
                        inputs[:batch_size],
                        precision,
                        args.warmup,
                        args.repeats,
                    )
                    metrics.update(agreements[precision])
                    metrics["checkpoint_test_accuracy"] = checkpoint_accuracy
                    metrics["checkpoint_loaded"] = 1.0
                    writer.add(RunRecord(
                        EXPERIMENT,
                        record_name,
                        args.trial_index,
                        parameter_count(fused_model),
                        0.0,
                        metrics,
                    ))
            del fused_model
        del base_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        assert_no_foreign_gpu_processes(args.allow_concurrent_gpu_processes)

    final_environment = collect_environment(device)
    if (
        environment.get("nvidia_smi_gpu")
        and final_environment.get("nvidia_smi_gpu")
        and environment["nvidia_smi_gpu"][0].split(",")[1].strip()
        != final_environment["nvidia_smi_gpu"][0].split(",")[1].strip()
    ):
        raise RuntimeError("GPU identity changed during the benchmark.")
    writer.summarize()


def expected_record_names(args, fused_enabled: bool) -> set[str]:
    names = {
        f"eager/{precision}/b{batch_size}/{model_name}"
        for precision in args.precisions
        for batch_size in args.batch_sizes
        for model_name in args.models
    }
    if not args.skip_training:
        names.update(
            f"train/{precision}/b{args.train_batch_size}/{model_name}"
            for precision in args.precisions
            for model_name in args.models
        )
    if fused_enabled and FUSED_SOURCE_NAME in args.models:
        names.update(
            f"fused_triton/{precision}/b{batch_size}/{FUSED_DISPLAY_NAME}"
            for precision in args.precisions
            for batch_size in args.batch_sizes
        )
    return names


def validate_completed_trials(args, fused_enabled: bool) -> None:
    runs_path = Path(args.output_dir) / EXPERIMENT / "runs.jsonl"
    runs = [
        json.loads(line)
        for line in runs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    observed: dict[str, set[int]] = {}
    for run in runs:
        trials = observed.setdefault(run["model"], set())
        if run["seed"] in trials:
            raise RuntimeError(
                f"Duplicate latency trial: {run['model']}, {run['seed']}."
            )
        trials.add(run["seed"])
    expected_trials = set(range(args.trials))
    missing = {
        name: sorted(expected_trials - observed.get(name, set()))
        for name in expected_record_names(args, fused_enabled)
        if observed.get(name, set()) != expected_trials
    }
    if missing:
        raise RuntimeError(f"Incomplete latency benchmark trials: {missing}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            f"{DATASET} classifier latency, throughput, memory, training-step, "
            "and fused DS inference benchmark."
        )
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="results_paper")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint-results", default=None)
    parser.add_argument(
        "--checkpoint-experiment",
        default=DEFAULT_CHECKPOINT_EXPERIMENT,
    )
    parser.add_argument("--checkpoint-seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=list(VISION_MODELS))
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 64])
    parser.add_argument(
        "--precisions", nargs="+", choices=("fp32", "fp16"), default=["fp32", "fp16"]
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--trial-index", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--train-warmup", type=int, default=20)
    parser.add_argument("--train-repeats", type=int, default=200)
    parser.add_argument("--profile-models", nargs="+", default=list(PROFILE_MODELS))
    parser.add_argument("--profile-warmup", type=int, default=10)
    parser.add_argument("--profile-steps", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--target-params", type=int, default=50_000)
    parser.add_argument("--param-tolerance", type=float, default=0.08)
    parser.add_argument("--disable-fused", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    parser.add_argument("--skip-profiling", action="store_true")
    parser.add_argument("--skip-checkpoint-verification", action="store_true")
    parser.add_argument("--allow-concurrent-gpu-processes", action="store_true")
    parser.add_argument("--allow-random-weights", action="store_true")
    parser.add_argument("--synthetic-data", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if any(batch_size <= 0 for batch_size in args.batch_sizes):
        raise ValueError("--batch-sizes must be positive.")
    if args.trials <= 0:
        raise ValueError("--trials must be positive.")
    if args.quick:
        args.device = "cpu"
        args.models = [FUSED_SOURCE_NAME, "ResNet-2D (Baseline)"]
        args.batch_sizes = [1, 2]
        args.precisions = ["fp32"]
        args.warmup = 1
        args.repeats = 2
        args.trials = 1
        args.train_batch_size = 2
        args.train_warmup = 1
        args.train_repeats = 1
        args.profile_warmup = 1
        args.profile_steps = 1
        args.disable_fused = True
        args.allow_random_weights = True
        args.synthetic_data = True
        args.skip_checkpoint_verification = True
    return args


def main() -> None:
    args = parse_args()
    if args.trial_index is not None:
        run_trial(args)
        return
    if args.quick:
        args.trial_index = 0
        run_trial(args)
        validate_completed_trials(args, fused_enabled=False)
        return

    runs_path = Path(args.output_dir) / EXPERIMENT / "runs.jsonl"
    if runs_path.exists() and not args.resume:
        raise RuntimeError(
            f"{runs_path} already exists. Use --resume or a fresh --output-dir."
        )
    base_arguments = list(sys.argv[1:])
    if "--resume" not in base_arguments:
        base_arguments.append("--resume")
    for trial_index in range(args.trials):
        command = [
            sys.executable,
            "-u",
            "-m",
            "experiments_paper.exp11_cifar_efficiency",
            *base_arguments,
            "--trial-index",
            str(trial_index),
        ]
        subprocess.run(command, check=True)
    fused_enabled = (
        args.device.startswith("cuda")
        and not args.disable_fused
        and triton_available()
    )
    validate_completed_trials(args, fused_enabled=fused_enabled)


if __name__ == "__main__":
    main()
