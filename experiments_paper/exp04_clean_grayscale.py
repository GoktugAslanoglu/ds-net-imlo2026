from __future__ import annotations

import argparse

from .clean_benchmark import PRIMARY_CLEAN_MODELS, run_clean_benchmark
from .clean_vision import GRAYSCALE_DATASETS
from .core import add_common_args


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-data clean accuracy on MNIST, Fashion-MNIST and USPS."
    )
    add_common_args(parser)
    parser.add_argument("--datasets", nargs="+", choices=GRAYSCALE_DATASETS, default=list(GRAYSCALE_DATASETS))
    parser.add_argument("--models", nargs="+", default=list(PRIMARY_CLEAN_MODELS))
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--test-samples", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument(
        "--save-checkpoints",
        action="store_true",
        help="Save each final model for classifier latency validation.",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--data-seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.quick:
        args.train_samples, args.test_samples = 128, 64
    run_clean_benchmark(
        args=args,
        experiment="exp04_clean_grayscale",
        dataset_names=args.datasets,
        default_epochs=50,
    )


if __name__ == "__main__":
    main()
