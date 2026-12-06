from __future__ import annotations

import argparse

import torch

from .budget import budgeted_model_2d
from .core import ResultWriter, RunRecord, Timer, add_common_args, default_device, parameter_count, seed_everything
from .data import ParameterizedShockDataset, make_loaders
from .models_2d import MODEL_NAMES_2D
from .train_eval import evaluate_regressor, train_regressor


def main() -> None:
    parser = argparse.ArgumentParser(description="Parameterized static-shock approximation.")
    add_common_args(parser)
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES_2D))
    parser.add_argument("--grid-size", type=int, default=64)
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--test-samples", type=int, default=800)
    parser.add_argument("--data-seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.quick:
        args.grid_size, args.train_samples, args.test_samples = 32, 128, 64
    epochs, batch_size = args.epochs or (2 if args.quick else 100), args.batch_size or 32
    device = default_device(args.device)
    train_data = ParameterizedShockDataset(args.train_samples, args.grid_size, args.data_seed)
    test_data = ParameterizedShockDataset(args.test_samples, args.grid_size, args.data_seed + 1)
    ood_data = ParameterizedShockDataset(args.test_samples, args.grid_size, args.data_seed + 2, ood=True)
    writer = ResultWriter(args.output_dir, "exp01_static_shocks", vars(args))
    in_ch = train_data.tensors[0].shape[1]
    for seed in args.seeds:
        for name in args.models:
            if writer.has(name, seed):
                continue
            seed_everything(seed)
            train_loader, test_loader = make_loaders(train_data, test_data, batch_size, seed, args.num_workers)
            _, ood_loader = make_loaders(train_data, ood_data, batch_size, seed, args.num_workers)
            model = budgeted_model_2d(
                name, in_ch, 1, args.target_params, args.param_tolerance
            ).to(device)
            with Timer() as timer:
                train_regressor(model, train_loader, device, epochs)
            metrics = {f"id_{k}": v for k, v in evaluate_regressor(model, test_loader, device).items()}
            metrics.update({f"ood_{k}": v for k, v in evaluate_regressor(model, ood_loader, device).items()})
            writer.add(RunRecord("exp01_static_shocks", name, seed, parameter_count(model), timer.seconds, metrics))
    writer.summarize()


if __name__ == "__main__":
    main()
