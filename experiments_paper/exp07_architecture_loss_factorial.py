from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import ResultWriter, RunRecord, Timer, add_common_args, default_device, parameter_count, seed_everything
from .data import BurgersOperatorDataset, make_loaders
from .ds_layers import SpatialDSLayer
from .train_eval import evaluate_regressor, train_regressor


class ControlledBlock(nn.Module):
    """Identical backbone; the only optional operation is DS leveling."""

    def __init__(self, channels: int, use_ds: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(channels)
        self.ds = SpatialDSLayer(channels) if use_ds else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = self.norm2(self.conv2(F.relu(self.norm1(self.conv1(x)))))
        return F.relu(x + self.ds(update))


class ControlledBackbone(nn.Module):
    def __init__(self, use_ds: bool, in_ch: int = 4, channels: int = 26):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ControlledBlock(channels, use_ds) for _ in range(4)])
        self.output = nn.Conv2d(channels, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(F.relu(self.input(x))))


def main() -> None:
    parser = argparse.ArgumentParser(description="2x2 architecture-by-loss causal control.")
    add_common_args(parser)
    parser.add_argument("--grid-x", type=int, default=64)
    parser.add_argument("--grid-t", type=int, default=64)
    parser.add_argument("--train-samples", type=int, default=1200)
    parser.add_argument("--test-samples", type=int, default=240)
    parser.add_argument("--data-seed", type=int, default=20260727)
    args = parser.parse_args()
    if args.quick:
        args.grid_x, args.grid_t, args.train_samples, args.test_samples = 32, 24, 24, 12
    epochs, batch_size = args.epochs or (2 if args.quick else 100), args.batch_size or 16
    train_data = BurgersOperatorDataset(args.train_samples, args.grid_x, args.grid_t, args.data_seed)
    test_data = BurgersOperatorDataset(args.test_samples, args.grid_x, args.grid_t, args.data_seed + 1)
    device = default_device(args.device)
    writer = ResultWriter(args.output_dir, "exp07_architecture_loss_factorial", vars(args))
    for seed in args.seeds:
        for use_ds in (False, True):
            for loss_name in ("mse", "hybrid"):
                seed_everything(seed)
                train_loader, test_loader = make_loaders(train_data, test_data, batch_size, seed, args.num_workers)
                model = ControlledBackbone(use_ds).to(device)
                name = f"{'DS' if use_ds else 'Plain'} backbone / {loss_name}"
                if writer.has(name, seed):
                    continue
                with Timer() as timer:
                    train_regressor(model, train_loader, device, epochs, loss_name=loss_name)
                metrics = evaluate_regressor(model, test_loader, device)
                writer.add(RunRecord(
                    "exp07_architecture_loss_factorial", name, seed,
                    parameter_count(model), timer.seconds, metrics,
                ))
    writer.summarize()


if __name__ == "__main__":
    main()
