from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch

from .budget import budgeted_model_2d
from .core import ResultWriter, RunRecord, add_common_args, default_device, parameter_count, seed_everything
from .fused_ds_triton import inject_fused_ds, triton_available
from .models_2d import MODEL_NAMES_2D


FUSED_SOURCE_NAME = "Spatial DS-Net (Ours)"
FUSED_RECORD_NAME = "Spatial DS-Net (Fused Triton)"


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark(
    model: torch.nn.Module,
    sample: torch.Tensor,
    warmup: int,
    repeats: int,
    inference_only: bool = False,
) -> dict[str, float]:
    for _ in range(warmup):
        with torch.inference_mode():
            model(sample)
    synchronize(sample.device)
    forward_times = []
    for _ in range(repeats):
        started = time.perf_counter()
        with torch.inference_mode():
            model(sample)
        synchronize(sample.device)
        forward_times.append(time.perf_counter() - started)
    median_forward = float(np.median(forward_times))
    metrics = {
        "forward_ms_median": 1000 * median_forward,
        "forward_ms_p10": 1000 * float(np.quantile(forward_times, 0.10)),
        "forward_ms_p90": 1000 * float(np.quantile(forward_times, 0.90)),
        "throughput_samples_per_second": sample.shape[0] / median_forward,
    }
    if sample.device.type == "cuda":
        metrics["peak_inference_memory_mb"] = (
            torch.cuda.max_memory_allocated(sample.device) / 2**20
        )
    if not inference_only:
        if sample.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(sample.device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        for _ in range(warmup):
            optimizer.zero_grad(set_to_none=True)
            model(sample).square().mean().backward()
        synchronize(sample.device)
        train_times = []
        for _ in range(repeats):
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            model(sample).square().mean().backward()
            optimizer.step()
            synchronize(sample.device)
            train_times.append(time.perf_counter() - started)
        metrics.update({
            "train_step_ms_median": 1000 * float(np.median(train_times)),
            "train_step_ms_p10": 1000 * float(np.quantile(train_times, 0.10)),
            "train_step_ms_p90": 1000 * float(np.quantile(train_times, 0.90)),
        })
        if sample.device.type == "cuda":
            metrics["peak_train_memory_mb"] = (
                torch.cuda.max_memory_allocated(sample.device) / 2**20
            )
    return metrics


def validate_fused(reference: torch.nn.Module, fused: torch.nn.Module, sample: torch.Tensor) -> float:
    reference.eval()
    fused.eval()
    with torch.inference_mode():
        expected = reference(sample)
        actual = fused(sample)
    maximum_error = float((expected - actual).abs().max())
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-4)
    return maximum_error


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fair eager benchmark plus latency-only fused Triton DS inference."
    )
    add_common_args(parser)
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES_2D))
    parser.add_argument("--resolutions", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--disable-fused", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.models, args.resolutions, args.repeats, args.warmup = [
            "ResNet-2D (Baseline)", FUSED_SOURCE_NAME
        ], [32], 3, 1
    batch_size = args.batch_size or 8
    device = default_device(args.device)
    if not args.disable_fused and device.type == "cuda" and not triton_available():
        raise RuntimeError("CUDA was selected but Triton is unavailable; install triton or pass --disable-fused.")
    writer = ResultWriter(args.output_dir, "exp10_efficiency", vars(args))
    for resolution in args.resolutions:
        for seed in args.seeds:
            for model_name in args.models:
                model = None
                record_name = f"r{resolution}/{model_name}"
                if not writer.has(record_name, seed):
                    seed_everything(seed)
                    model = budgeted_model_2d(
                        model_name, 4, 1, args.target_params, args.param_tolerance
                    ).to(device).eval()
                    sample = torch.randn(
                        batch_size, 4, resolution, resolution, device=device
                    )
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    metrics = benchmark(model, sample, args.warmup, args.repeats)
                    writer.add(RunRecord(
                        "exp10_efficiency",
                        record_name,
                        seed,
                        parameter_count(model),
                        0.0,
                        metrics,
                    ))
                    del model
                    del sample
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                if (
                    model_name == FUSED_SOURCE_NAME
                    and not args.disable_fused
                    and device.type == "cuda"
                ):
                    fused_name = f"r{resolution}/{FUSED_RECORD_NAME}"
                    if writer.has(fused_name, seed):
                        continue
                    seed_everything(seed)
                    reference = budgeted_model_2d(
                        model_name, 4, 1, args.target_params, args.param_tolerance
                    ).to(device).eval()
                    fused = inject_fused_ds(copy.deepcopy(reference)).eval()
                    sample = torch.randn(
                        batch_size, 4, resolution, resolution, device=device
                    )
                    maximum_error = validate_fused(reference, fused, sample)
                    del reference
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    metrics = benchmark(
                        fused, sample, args.warmup, args.repeats, inference_only=True
                    )
                    metrics["eager_agreement_max_abs"] = maximum_error
                    writer.add(RunRecord(
                        "exp10_efficiency",
                        fused_name,
                        seed,
                        parameter_count(fused),
                        0.0,
                        metrics,
                    ))
    writer.summarize()


if __name__ == "__main__":
    main()
