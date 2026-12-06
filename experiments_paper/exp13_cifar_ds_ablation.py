from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .budget import closest_model
from .clean_vision import CleanVisionData, load_clean_dataset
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


# These are the DS-layer interventions from the paper's exp03 ablation, adapted
# from the Burgers x/t axes to the CIFAR-10 x/y image axes.
VARIANTS: dict[str, dict[str, object]] = {
    "Full DS (x->y)": {},
    "No gating": {"gating": False},
    "No scaling": {"scaling": False},
    "Reverse (y->x)": {"order": "yx"},
    "Simultaneous": {"simultaneous": True},
    "Fixed beta=3": {"beta": 3.0, "learnable_beta": False},
    "Fixed beta=15": {"beta": 15.0, "learnable_beta": False},
    "Fixed beta=50": {"beta": 50.0, "learnable_beta": False},
}


class AblatedVisionBlock(nn.Module):
    def __init__(self, channels: int, ds_kwargs: dict[str, object]):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.BatchNorm2d(channels)
        self.ds = SpatialDSLayer(channels, **ds_kwargs)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        update = F.relu(self.norm(self.conv(inputs)))
        return inputs + self.ds(update)


class AblatedVisionClassifier(nn.Module):
    """The exp09 controlled backbone with only DS-layer internals changed."""

    def __init__(
        self,
        in_ch: int,
        classes: int,
        channels: int,
        ds_kwargs: dict[str, object],
    ):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.Sequential(
            *[AblatedVisionBlock(channels, ds_kwargs) for _ in range(4)]
        )
        self.head = nn.Linear(channels, classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.blocks(F.relu(self.input(inputs)))
        return self.head(F.adaptive_avg_pool2d(features, 1).flatten(1))


def _synthetic_quick_data(seed: int) -> CleanVisionData:
    """Offline smoke-test data. Results from this path are never reportable."""
    generator = torch.Generator().manual_seed(seed)
    train = TensorDataset(
        torch.randn(128, 3, 32, 32, generator=generator),
        torch.randint(0, 10, (128,), generator=generator),
    )
    test = TensorDataset(
        torch.randn(64, 3, 32, 32, generator=generator),
        torch.randint(0, 10, (64,), generator=generator),
    )
    return CleanVisionData(train=train, test=test, in_channels=3, image_size=32)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled CIFAR-10 component ablation of gating, scaling, axis order, "
            "simultaneous leveling, and beta in the DS layer."
        )
    )
    add_common_args(parser)
    parser.add_argument("--train-samples", type=int, default=None)
    parser.add_argument("--test-samples", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=1.5e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--data-seed", type=int, default=20260727)
    args = parser.parse_args()

    epochs = args.epochs or (2 if args.quick else 75)
    batch_size = args.batch_size or 128
    device = default_device(args.device)
    data = (
        _synthetic_quick_data(args.data_seed)
        if args.quick
        else load_clean_dataset("cifar10", args.data_dir)
    )
    train = deterministic_subset(data.train, args.train_samples, args.data_seed)
    test = deterministic_subset(data.test, args.test_samples, args.data_seed + 1)

    budget_template = closest_model(
        "CIFAR DS ablation backbone width selector",
        lambda width: AblatedVisionClassifier(
            data.in_channels, data.classes, width, VARIANTS["Full DS (x->y)"]
        ),
        range(4, 193),
        args.target_params,
        args.param_tolerance,
    )
    controlled_width = budget_template.input.out_channels

    config = {
        **vars(args),
        "dataset": "cifar10",
        "effective_epochs": epochs,
        "effective_batch_size": batch_size,
        "controlled_width": controlled_width,
        "reportable": not args.quick,
        "variants": VARIANTS,
    }
    writer = ResultWriter(
        args.output_dir,
        "exp13_cifar_ds_ablation",
        config,
        resume_keys=(
            "dataset",
            "seeds",
            "effective_epochs",
            "effective_batch_size",
            "learning_rate",
            "label_smoothing",
            "target_params",
            "param_tolerance",
            "train_samples",
            "test_samples",
            "data_seed",
            "quick",
            "variants",
        ),
    )

    audit: dict[str, dict[str, int | float]] = {}
    for name, ds_kwargs in VARIANTS.items():
        model = AblatedVisionClassifier(
            data.in_channels, data.classes, controlled_width, ds_kwargs
        )
        parameters = parameter_count(model)
        deviation = abs(parameters - args.target_params) / args.target_params
        audit[name] = {
            "trainable_parameters": parameters,
            "relative_deviation": deviation,
        }
        if deviation > args.param_tolerance:
            raise RuntimeError(
                f"{name}: {parameters:,} trainable parameters is outside the "
                f"declared {args.param_tolerance:.1%} tolerance."
            )
        print(
            f"[budget] variant={name} width={controlled_width} "
            f"parameters={parameters:,} deviation={deviation:.2%}",
            flush=True,
        )
    audit_path = Path(args.output_dir) / "exp13_cifar_ds_ablation" / "parameter_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")

    for seed in args.seeds:
        for name, ds_kwargs in VARIANTS.items():
            record_name = f"cifar10/{name}"
            if writer.has(record_name, seed):
                continue
            # Reusing the same seed for each variant pairs initialization, loader
            # order, and augmentation RNG. DS parameters use constant initializers,
            # so shared convolutional and classifier weights remain matched.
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
            model = AblatedVisionClassifier(
                data.in_channels, data.classes, controlled_width, ds_kwargs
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
            writer.add(
                RunRecord(
                    "exp13_cifar_ds_ablation",
                    record_name,
                    seed,
                    parameter_count(model),
                    timer.seconds,
                    metrics,
                )
            )
    writer.summarize()


if __name__ == "__main__":
    main()
