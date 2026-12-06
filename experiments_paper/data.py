from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset

from .core import log, make_generator


def _mesh(size_y: int, size_x: int) -> tuple[torch.Tensor, torch.Tensor]:
    y = torch.linspace(-1, 1, size_y)
    x = torch.linspace(-1, 1, size_x)
    return torch.meshgrid(y, x, indexing="ij")


class ParameterizedShockDataset(TensorDataset):
    """Learnable family of 2D fields: all random function parameters are inputs."""

    def __init__(self, samples: int, grid_size: int, seed: int, ood: bool = False):
        log(
            f"[data] generating parameterized shocks: samples={samples}, "
            f"grid={grid_size}x{grid_size}, ood={ood}"
        )
        generator = torch.Generator().manual_seed(seed)
        grid_y, grid_x = _mesh(grid_size, grid_size)
        inputs, targets = [], []
        for _ in range(samples):
            if ood:
                w1 = torch.randint(4, 7, (), generator=generator).float()
                w2 = torch.randint(4, 7, (), generator=generator).float()
                center_scale, amp_scale = 0.95, 1.35
            else:
                w1 = torch.randint(1, 4, (), generator=generator).float()
                w2 = torch.randint(1, 4, (), generator=generator).float()
                center_scale, amp_scale = 0.70, 1.0
            centers = (torch.rand(4, generator=generator) - 0.5) * 2 * center_scale
            cx1, cy1, cx2, cy2 = centers
            a1 = amp_scale * (2.0 + torch.rand((), generator=generator))
            a2 = -amp_scale * (1.5 + torch.rand((), generator=generator))
            width1 = 45.0 + 35.0 * torch.rand((), generator=generator)
            width2 = 60.0 + 40.0 * torch.rand((), generator=generator)
            smooth = torch.sin(w1 * math.pi * grid_x) * torch.cos(w2 * math.pi * grid_y)
            ripple = 0.15 * torch.sin(8 * math.pi * (grid_x.square() + grid_y.square()))
            shock1 = a1 * torch.exp(-width1 * ((grid_x - cx1).square() + (grid_y - cy1).square()))
            shock2 = a2 * torch.exp(-width2 * ((grid_x - cx2).square() + (grid_y - cy2).square()))
            target = smooth + ripple + shock1 + shock2
            parameters = torch.tensor([w1, w2, cx1, cy1, cx2, cy2, a1, a2, width1 / 100, width2 / 100])
            parameter_maps = parameters[:, None, None].expand(-1, grid_size, grid_size)
            inputs.append(torch.cat([grid_x[None], grid_y[None], parameter_maps], dim=0))
            targets.append(target[None])
        super().__init__(torch.stack(inputs), torch.stack(targets))
        log("[data] parameterized shocks ready")


def solve_viscous_burgers(
    initial: np.ndarray,
    viscosity: float,
    output_steps: int,
    final_time: float,
) -> np.ndarray:
    """Rusanov finite-volume flux plus centered viscous term, periodic boundary."""
    u = initial.astype(np.float64).copy()
    nx = len(u)
    dx = 2.0 / nx
    trajectory = np.empty((output_steps, nx), dtype=np.float32)
    trajectory[0] = u
    time_now = 0.0
    output_times = np.linspace(0.0, final_time, output_steps)
    for output_index in range(1, output_steps):
        target_time = output_times[output_index]
        while time_now < target_time - 1e-12:
            advective_dt = 0.35 * dx / max(float(np.max(np.abs(u))), 1e-4)
            diffusive_dt = 0.40 * dx * dx / max(viscosity, 1e-8)
            dt = min(advective_dt, diffusive_dt, target_time - time_now)
            right = np.roll(u, -1)
            flux = 0.5 * u**2
            right_flux = 0.5 * right**2
            interface = 0.5 * (flux + right_flux) - 0.5 * np.maximum(np.abs(u), np.abs(right)) * (right - u)
            convection = -(interface - np.roll(interface, 1)) / dx
            diffusion = viscosity * (right - 2 * u + np.roll(u, 1)) / (dx * dx)
            u = u + dt * (convection + diffusion)
            time_now += dt
        trajectory[output_index] = u
    return trajectory


class BurgersOperatorDataset(TensorDataset):
    """Maps initial condition and viscosity to a full viscous-Burgers trajectory."""

    def __init__(
        self,
        samples: int,
        grid_x: int,
        grid_t: int,
        seed: int,
        ood: bool = False,
        final_time: float = 0.8,
    ):
        log(
            f"[data] solving viscous Burgers: samples={samples}, "
            f"grid={grid_t}x{grid_x}, ood={ood}"
        )
        rng = np.random.default_rng(seed)
        x = np.linspace(-1, 1, grid_x, endpoint=False, dtype=np.float32)
        t = np.linspace(0, final_time, grid_t, dtype=np.float32)
        grid_t_values, grid_x_values = np.meshgrid(t, x, indexing="ij")
        inputs, targets = [], []
        report_every = max(1, samples // 10)
        for sample_index in range(samples):
            if ood:
                amplitude = rng.uniform(1.15, 1.45)
                viscosity = rng.uniform(0.001, 0.004)
                harmonic = int(rng.integers(3, 5))
            else:
                amplitude = rng.uniform(0.65, 1.15)
                viscosity = rng.uniform(0.005, 0.03)
                harmonic = int(rng.integers(1, 3))
            phase = rng.uniform(-math.pi, math.pi)
            offset = rng.uniform(-0.15, 0.15)
            initial = (
                offset
                + amplitude * np.sin(math.pi * x + phase)
                + 0.20 * np.sin(harmonic * math.pi * x - 0.5 * phase)
            )
            solution = solve_viscous_burgers(initial, viscosity, grid_t, final_time)
            u0_map = np.broadcast_to(initial[None, :], (grid_t, grid_x))
            nu_map = np.full_like(u0_map, viscosity)
            model_input = np.stack([grid_x_values, grid_t_values, u0_map, nu_map], axis=0)
            inputs.append(torch.from_numpy(model_input.astype(np.float32)))
            targets.append(torch.from_numpy(solution[None]))
            if (sample_index + 1) % report_every == 0 or sample_index + 1 == samples:
                log(f"[data] Burgers {sample_index + 1}/{samples}")
        super().__init__(torch.stack(inputs), torch.stack(targets))
        log("[data] viscous Burgers dataset ready")


def make_loaders(
    train_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int,
    train_seed: int,
    workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    train = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=make_generator(train_seed),
        num_workers=workers,
    )
    test = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    return train, test


def corrupt_image(image: torch.Tensor, seed: int, gaussian_std: float, impulse_probability: float) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    noisy = image + torch.randn(image.shape, generator=generator, dtype=image.dtype) * gaussian_std
    mask = torch.rand(image.shape, generator=generator, dtype=image.dtype)
    noisy[mask < impulse_probability / 2] = 0.0
    noisy[(mask >= impulse_probability / 2) & (mask < impulse_probability)] = 1.0
    return noisy.clamp(0, 1)


class FixedDenoisingDataset(Dataset):
    """Each index always receives the same corruption for fair paired evaluation."""

    def __init__(self, clean: Dataset, seed: int, gaussian_std: float, impulse_probability: float):
        self.clean = clean
        self.seed = seed
        self.gaussian_std = gaussian_std
        self.impulse_probability = impulse_probability

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        clean, _ = self.clean[index]
        noisy = corrupt_image(clean, self.seed + 1_000_003 * int(index), self.gaussian_std, self.impulse_probability)
        return noisy, clean


class HuggingFaceCIFAR10(Dataset):
    """Minimal PyTorch wrapper around the official HF uoft-cs/cifar10 splits."""

    def __init__(self, split, transform):
        self.split = split
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        item = self.split[int(index)]
        image = item["img"] if "img" in item else item["image"]
        return self.transform(image), int(item["label"])


def load_hf_cifar10(data_dir: str | Path, transform) -> tuple[Dataset, Dataset]:
    return load_hf_cifar10_transforms(data_dir, transform, transform)


def load_hf_cifar10_transforms(
    data_dir: str | Path,
    train_transform,
    test_transform,
) -> tuple[Dataset, Dataset]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt; CIFAR-10 requires Hugging Face datasets.") from exc
    log("[data] loading Hugging Face dataset: uoft-cs/cifar10")
    dataset = load_dataset("uoft-cs/cifar10", cache_dir=str(data_dir))
    train = HuggingFaceCIFAR10(dataset["train"], train_transform)
    test = HuggingFaceCIFAR10(dataset["test"], test_transform)
    log(f"[data] HF CIFAR-10 ready: train={len(train)}, test={len(test)}")
    return train, test


class FixedClassificationCorruption(Dataset):
    def __init__(self, clean: Dataset, seed: int, probability: float):
        self.clean, self.seed, self.probability = clean, seed, probability

    def __len__(self) -> int:
        return len(self.clean)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        clean, label = self.clean[index]
        unit = (clean + 1) / 2
        noisy = corrupt_image(unit, self.seed + 1_000_003 * int(index), 0.0, self.probability)
        return clean, noisy * 2 - 1, int(label)


def deterministic_subset(dataset: Dataset, count: int | None, seed: int) -> Dataset:
    if count is None or count >= len(dataset):
        return dataset
    indices = torch.randperm(len(dataset), generator=make_generator(seed))[:count].tolist()
    return Subset(dataset, indices)


@dataclass
class ArrayTask:
    train: TensorDataset
    test: TensorDataset
    task: str
    input_size: int
    target_scaler: StandardScaler | None
    class_weights: torch.Tensor | None = None


def _tensor_task(
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    task: str,
) -> ArrayTask:
    from sklearn.preprocessing import StandardScaler

    x_scaler = StandardScaler()
    x_train = x_scaler.fit_transform(x_train)
    x_test = x_scaler.transform(x_test)
    target_scaler = None
    class_weights = None
    if task == "regression":
        target_scaler = StandardScaler()
        y_train = target_scaler.fit_transform(y_train.reshape(-1, 1))
        y_test = target_scaler.transform(y_test.reshape(-1, 1))
        train_y = torch.tensor(y_train, dtype=torch.float32)
        test_y = torch.tensor(y_test, dtype=torch.float32)
    else:
        y_train = y_train.astype(np.int64)
        y_test = y_test.astype(np.int64)
        train_y = torch.tensor(y_train, dtype=torch.long)
        test_y = torch.tensor(y_test, dtype=torch.long)
        counts = np.bincount(y_train, minlength=2)
        class_weights = torch.tensor(len(y_train) / (2 * np.maximum(counts, 1)), dtype=torch.float32)
    train = TensorDataset(torch.tensor(x_train, dtype=torch.float32), train_y)
    test = TensorDataset(torch.tensor(x_test, dtype=torch.float32), test_y)
    return ArrayTask(train, test, task, x_train.shape[1], target_scaler, class_weights)


def california_housing_task(seed: int) -> ArrayTask:
    from sklearn.datasets import fetch_california_housing
    from sklearn.model_selection import train_test_split

    data = fetch_california_housing()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=seed
    )
    return _tensor_task(x_train, x_test, y_train, y_test, "regression")


def breast_cancer_task(seed: int) -> ArrayTask:
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    data = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=seed, stratify=data.target
    )
    return _tensor_task(x_train, x_test, y_train, y_test, "classification")


def lorenz_task(seed: int, steps: int = 12000, window: int = 64, gap: int = 64) -> ArrayTask:
    """Chronological split with a gap; no randomly split overlapping windows."""
    dt = 0.005
    values = np.empty(steps, dtype=np.float64)
    x, y, z = 0.1, 0.0, 0.0
    for i in range(steps):
        dx = 10 * (y - x)
        dy = x * (28 - z) - y
        dz = x * y - (8 / 3) * z
        x += dt * dx
        y += dt * dy
        z += dt * dz
        values[i] = x
    windows = np.stack([values[i : i + window] for i in range(steps - window)])
    targets = values[window:]
    boundary = int(0.8 * len(windows))
    return _tensor_task(
        windows[: boundary - gap],
        windows[boundary:],
        targets[: boundary - gap],
        targets[boundary:],
        "regression",
    )


def ecg5000_task(data_dir: str | Path) -> ArrayTask:
    """Real UCR ECG5000: class 1 is normal, classes 2--5 are anomalies."""
    try:
        from tslearn.datasets import UCR_UEA_datasets
    except ImportError as exc:
        raise RuntimeError("Install requirements.txt; ECG5000 requires tslearn.") from exc
    archive = UCR_UEA_datasets(use_cache=True)
    x_train, y_train, x_test, y_test = archive.load_dataset("ECG5000")
    if x_train is None:
        raise RuntimeError("Could not download ECG5000 from the UCR archive.")
    x_train = np.nan_to_num(x_train[..., 0])
    x_test = np.nan_to_num(x_test[..., 0])
    y_train = (np.asarray(y_train, dtype=np.float64) != 1.0).astype(np.int64)
    y_test = (np.asarray(y_test, dtype=np.float64) != 1.0).astype(np.int64)
    return _tensor_task(x_train, x_test, y_train, y_test, "classification")


ARRAY_TASKS: dict[str, Callable[..., ArrayTask]] = {
    "california_housing": california_housing_task,
    "breast_cancer": breast_cancer_task,
    "lorenz": lorenz_task,
}
