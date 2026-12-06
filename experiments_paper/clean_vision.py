from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import Dataset
from torchvision import datasets, transforms

from .data import load_hf_cifar10_transforms


@dataclass(frozen=True)
class CleanVisionData:
    train: Dataset
    test: Dataset
    in_channels: int
    image_size: int
    classes: int = 10


DATASET_NAMES = ("mnist", "fashion_mnist", "usps", "svhn", "cifar10", "stl10")
GRAYSCALE_DATASETS = ("mnist", "fashion_mnist", "usps")
COLOR_DATASETS = ("svhn", "cifar10")


def _normalize(mean: tuple[float, ...], std: tuple[float, ...]):
    return transforms.Normalize(mean, std)


def load_clean_dataset(name: str, data_dir: str | Path) -> CleanVisionData:
    root = str(data_dir)
    if name == "stl10":
        normalize = _normalize((0.4467, 0.4398, 0.4066), (0.2603, 0.2566, 0.2713))
        train_transform = transforms.Compose([
            transforms.RandomCrop(96, padding=12),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        test_transform = transforms.Compose([transforms.ToTensor(), normalize])
        train = datasets.STL10(root, split="train", download=True, transform=train_transform)
        test = datasets.STL10(root, split="test", download=True, transform=test_transform)
        return CleanVisionData(train, test, in_channels=3, image_size=96)
    if name == "mnist":
        normalize = _normalize((0.1307,), (0.3081,))
        train_transform = transforms.Compose([
            transforms.RandomCrop(28, padding=3),
            transforms.ToTensor(),
            normalize,
        ])
        test_transform = transforms.Compose([transforms.ToTensor(), normalize])
        train = datasets.MNIST(root, train=True, download=True, transform=train_transform)
        test = datasets.MNIST(root, train=False, download=True, transform=test_transform)
        return CleanVisionData(train, test, 1, 28)
    if name == "fashion_mnist":
        normalize = _normalize((0.2860,), (0.3530,))
        train_transform = transforms.Compose([
            transforms.RandomCrop(28, padding=3),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        test_transform = transforms.Compose([transforms.ToTensor(), normalize])
        train = datasets.FashionMNIST(root, train=True, download=True, transform=train_transform)
        test = datasets.FashionMNIST(root, train=False, download=True, transform=test_transform)
        return CleanVisionData(train, test, 1, 28)
    if name == "usps":
        normalize = _normalize((0.2469,), (0.2989,))
        train_transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.RandomCrop(28, padding=3),
            transforms.ToTensor(),
            normalize,
        ])
        test_transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            normalize,
        ])
        train = datasets.USPS(root, train=True, download=True, transform=train_transform)
        test = datasets.USPS(root, train=False, download=True, transform=test_transform)
        return CleanVisionData(train, test, 1, 28)
    if name == "svhn":
        normalize = _normalize(
            (0.4377, 0.4438, 0.4728),
            (0.1980, 0.2010, 0.1970),
        )
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            normalize,
        ])
        test_transform = transforms.Compose([transforms.ToTensor(), normalize])
        train = datasets.SVHN(root, split="train", download=True, transform=train_transform)
        test = datasets.SVHN(root, split="test", download=True, transform=test_transform)
        return CleanVisionData(train, test, 3, 32)
    if name == "cifar10":
        normalize = _normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616),
        )
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        test_transform = transforms.Compose([transforms.ToTensor(), normalize])
        train, test = load_hf_cifar10_transforms(
            root, train_transform, test_transform
        )
        return CleanVisionData(train, test, 3, 32)
    raise ValueError(f"Unknown clean vision dataset: {name}")
