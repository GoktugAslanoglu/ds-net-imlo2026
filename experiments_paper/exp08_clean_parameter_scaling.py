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


DEFAULT_MODELS = ("ConvNeXt Lite", "Spatial DS-Net (Ours)")
DEFAULT_DATASETS = ("fashion_mnist", "cifar10")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean accuracy versus trainable parameter budget."
    )
    add_common_args(parser)
    parser.add_argument("--datasets", nargs="+", choices=DEFAULT_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--parameter-budgets", type=int, nargs="+", default=[25_000, 50_000, 100_000])
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--test-samples", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--data-seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.quick:
        args.parameter_budgets, args.train_samples, args.test_samples = [25_000], 128, 64
    epochs = args.epochs or (2 if args.quick else 75)
    batch_size = args.batch_size or 128
    device = default_device(args.device)
    writer = ResultWriter(args.output_dir, "exp08_clean_parameter_scaling", vars(args))
    for dataset_name in args.datasets:
        data = load_clean_dataset(dataset_name, args.data_dir)
        train = deterministic_subset(data.train, args.train_samples, args.data_seed)
        test = deterministic_subset(data.test, args.test_samples, args.data_seed + 1)
        test_loader = DataLoader(
            test,
            batch_size=batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=args.num_workers > 0,
        )
        for budget in args.parameter_budgets:
            for seed in args.seeds:
                for model_name in args.models:
                    record_name = f"{dataset_name}/p{budget}/{model_name}"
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
                        budget,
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
                    metrics["target_parameter_budget"] = float(budget)
                    writer.add(RunRecord(
                        "exp08_clean_parameter_scaling",
                        record_name,
                        seed,
                        parameter_count(model),
                        timer.seconds,
                        metrics,
                    ))
    writer.summarize()


if __name__ == "__main__":
    main()
