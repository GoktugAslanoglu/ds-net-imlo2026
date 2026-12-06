from __future__ import annotations

import argparse

from torch.utils.data import DataLoader

from .budget import budgeted_vision_model
from .clean_vision import load_clean_dataset
from .core import (
    ResultWriter,
    RunRecord,
    Timer,
    add_common_args,
    default_device,
    make_generator,
    parameter_count,
    seed_everything,
)
from .data import deterministic_subset
from .train_eval import evaluate_classifier, train_classifier


DEFAULT_MODELS = ("Standard MLP", "ConvNeXt Lite", "Spatial DS-Net (Ours)")
DEFAULT_DATASETS = ("fashion_mnist", "cifar10")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean-accuracy sample-efficiency curves with nested training subsets."
    )
    add_common_args(parser)
    parser.add_argument("--datasets", nargs="+", choices=DEFAULT_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.10, 0.25, 0.50, 1.00])
    parser.add_argument("--test-samples", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--data-seed", type=int, default=20260727)
    args = parser.parse_args()
    if any(not 0 < fraction <= 1 for fraction in args.fractions):
        raise ValueError("--fractions must be in (0, 1].")
    if args.quick:
        args.fractions, args.test_samples = [0.02], 64
    epochs = args.epochs or (2 if args.quick else 75)
    batch_size = args.batch_size or 128
    device = default_device(args.device)
    writer = ResultWriter(args.output_dir, "exp06_clean_sample_efficiency", vars(args))
    for dataset_name in args.datasets:
        data = load_clean_dataset(dataset_name, args.data_dir)
        test = deterministic_subset(data.test, args.test_samples, args.data_seed + 1)
        test_loader = DataLoader(
            test,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )
        for fraction in args.fractions:
            count = max(1, round(fraction * len(data.train)))
            train = deterministic_subset(data.train, count, args.data_seed)
            for seed in args.seeds:
                for model_name in args.models:
                    record_name = f"{dataset_name}/n{count}/{model_name}"
                    if writer.has(record_name, seed):
                        continue
                    seed_everything(seed)
                    train_loader = DataLoader(
                        train,
                        batch_size=batch_size,
                        shuffle=True,
                        generator=make_generator(seed),
                        num_workers=args.num_workers,
                        pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0,
                    )
                    model = budgeted_vision_model(
                        model_name,
                        args.target_params,
                        args.param_tolerance,
                        in_ch=data.in_channels,
                        classes=data.classes,
                        image_size=data.image_size,
                    ).to(device)
                    with Timer() as timer:
                        train_classifier(
                            model,
                            train_loader,
                            device,
                            epochs,
                            learning_rate=args.learning_rate,
                            label_smoothing=args.label_smoothing,
                            cosine_decay=True,
                        )
                    metrics = evaluate_classifier(model, test_loader, device)
                    metrics["train_examples"] = float(count)
                    metrics["train_fraction"] = float(fraction)
                    writer.add(RunRecord(
                        "exp06_clean_sample_efficiency",
                        record_name,
                        seed,
                        parameter_count(model),
                        timer.seconds,
                        metrics,
                    ))
    writer.summarize()


if __name__ == "__main__":
    main()
