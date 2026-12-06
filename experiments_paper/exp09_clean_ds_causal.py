from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .budget import closest_model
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
from .ds_layers import SpatialDSLayer
from .train_eval import evaluate_classifier, train_classifier


DEFAULT_DATASETS = ("fashion_mnist", "svhn", "cifar10")


class ControlledVisionBlock(nn.Module):
    def __init__(self, channels: int, use_ds: bool):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.BatchNorm2d(channels)
        self.ds = SpatialDSLayer(channels) if use_ds else nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        update = F.relu(self.norm(self.conv(inputs)))
        return inputs + self.ds(update)


class ControlledVisionClassifier(nn.Module):
    def __init__(self, in_ch: int, classes: int, channels: int, use_ds: bool):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[
            ControlledVisionBlock(channels, use_ds) for _ in range(4)
        ])
        self.head = nn.Linear(channels, classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.blocks(F.relu(self.input(inputs)))
        return self.head(F.adaptive_avg_pool2d(features, 1).flatten(1))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Causal clean-accuracy control: identical backbone with or without DS leveling."
    )
    add_common_args(parser)
    parser.add_argument("--datasets", nargs="+", choices=DEFAULT_DATASETS, default=list(DEFAULT_DATASETS))
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--test-samples", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--data-seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.quick:
        args.datasets, args.train_samples, args.test_samples = ["fashion_mnist"], 128, 64
    epochs = args.epochs or (2 if args.quick else 75)
    batch_size = args.batch_size or 128
    device = default_device(args.device)
    writer = ResultWriter(args.output_dir, "exp09_clean_ds_causal", vars(args))
    for dataset_name in args.datasets:
        data = load_clean_dataset(dataset_name, args.data_dir)
        train = deterministic_subset(data.train, args.train_samples, args.data_seed)
        test = deterministic_subset(data.test, args.test_samples, args.data_seed + 1)
        budget_template = closest_model(
            "DS backbone width selector",
            lambda width: ControlledVisionClassifier(
                data.in_channels, data.classes, width, True
            ),
            range(4, 193),
            args.target_params,
            args.param_tolerance,
        )
        controlled_width = budget_template.input.out_channels
        for seed in args.seeds:
            for use_ds in (False, True):
                variant = "DS backbone (Ours)" if use_ds else "Plain backbone"
                record_name = f"{dataset_name}/{variant}"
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
                test_loader = DataLoader(
                    test,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=device.type == "cuda",
                    persistent_workers=args.num_workers > 0,
                )
                model = ControlledVisionClassifier(
                    data.in_channels,
                    data.classes,
                    controlled_width,
                    use_ds,
                ).to(device)
                deviation = abs(parameter_count(model) - args.target_params) / args.target_params
                if deviation > args.param_tolerance:
                    raise RuntimeError(
                        f"{record_name}: {parameter_count(model):,} parameters is outside "
                        f"the declared tolerance."
                    )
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
                writer.add(RunRecord(
                    "exp09_clean_ds_causal",
                    record_name,
                    seed,
                    parameter_count(model),
                    timer.seconds,
                    metrics,
                ))
    writer.summarize()


if __name__ == "__main__":
    main()
