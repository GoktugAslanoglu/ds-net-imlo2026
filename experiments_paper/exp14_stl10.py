"""Rerun the documented supervised STL-10 protocol from the project archive."""

import argparse

from .clean_benchmark import PRIMARY_CLEAN_MODELS, run_clean_benchmark
from .core import add_common_args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser)
    parser.set_defaults(seeds=[0, 1], batch_size=64)
    models = [name for name in PRIMARY_CLEAN_MODELS if name not in
              {"Standard MLP", "MLP-Mixer Lite"}]
    parser.add_argument("--models", nargs="+", choices=models, default=models)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--data-seed", type=int, default=20260727)
    parser.add_argument("--save-checkpoints", action="store_true")
    args = parser.parse_args()
    args.train_samples, args.test_samples = (128, 64) if args.quick else (None, None)
    run_clean_benchmark(
        args=args,
        experiment="exp14_stl10_full",
        dataset_names=["stl10"],
        default_epochs=50,
    )


if __name__ == "__main__":
    main()
