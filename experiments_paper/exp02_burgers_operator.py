from __future__ import annotations

import argparse

from .budget import budgeted_model_2d
from .core import ResultWriter, RunRecord, Timer, add_common_args, default_device, parameter_count, seed_everything
from .data import BurgersOperatorDataset, make_loaders
from .models_2d import MODEL_NAMES_2D
from .train_eval import evaluate_regressor, train_regressor


MODELS = (*MODEL_NAMES_2D, "ConvGRU (Recurrent)")


def main() -> None:
    parser = argparse.ArgumentParser(description="True viscous-Burgers neural-operator benchmark.")
    add_common_args(parser)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--grid-x", type=int, default=64)
    parser.add_argument("--grid-t", type=int, default=64)
    parser.add_argument("--train-samples", type=int, default=1200)
    parser.add_argument("--test-samples", type=int, default=240)
    parser.add_argument("--data-seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.quick:
        args.grid_x, args.grid_t, args.train_samples, args.test_samples = 32, 24, 24, 12
    epochs, batch_size = args.epochs or (2 if args.quick else 100), args.batch_size or 16
    device = default_device(args.device)
    train_data = BurgersOperatorDataset(args.train_samples, args.grid_x, args.grid_t, args.data_seed)
    test_data = BurgersOperatorDataset(args.test_samples, args.grid_x, args.grid_t, args.data_seed + 1)
    ood_data = BurgersOperatorDataset(args.test_samples, args.grid_x, args.grid_t, args.data_seed + 2, ood=True)
    writer = ResultWriter(args.output_dir, "exp02_burgers_operator", vars(args))
    for seed in args.seeds:
        for name in args.models:
            if writer.has(name, seed):
                continue
            seed_everything(seed)
            train_loader, test_loader = make_loaders(train_data, test_data, batch_size, seed, args.num_workers)
            _, ood_loader = make_loaders(train_data, ood_data, batch_size, seed, args.num_workers)
            model = budgeted_model_2d(
                name, 4, 1, args.target_params, args.param_tolerance
            ).to(device)
            with Timer() as timer:
                train_regressor(model, train_loader, device, epochs)
            metrics = {f"id_{k}": v for k, v in evaluate_regressor(model, test_loader, device).items()}
            metrics.update({f"ood_{k}": v for k, v in evaluate_regressor(model, ood_loader, device).items()})
            writer.add(RunRecord("exp02_burgers_operator", name, seed, parameter_count(model), timer.seconds, metrics))
    writer.summarize()


if __name__ == "__main__":
    main()
