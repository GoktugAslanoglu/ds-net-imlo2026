from __future__ import annotations

from collections.abc import Callable, Iterable

import torch.nn as nn

from .core import log, parameter_count
from .models_1d import (
    BiGRU, ConvNeXt1D, FNO1D, FTTransformerLite, MLP1D, RBFKAN1D,
    SIREN1D, TCN, TabNetLite, TabResNet, UniversalDSNet,
)
from .models_2d import (
    ConvGRU2D, CoordinateMLP, DenseNet2D, FNO2D, FourierMLP,
    PlainConvNet, RBFKAN2D, ResNet2D, SIREN2D, SpatialDSNet, WIRE2D,
)
from .models_vision import (
    ConvClassifier, ConvNeXtClassifier, ConvNeXtDenoiser, DSClassifier,
    DSDenoiser, DnCNN, KANClassifier, MLPMixerLite, MLPClassifier,
    NAFNetLite, RestormerLite, SirenClassifier, UNetLite, ViTLite,
)


def closest_model(
    name: str,
    builder: Callable[[int], nn.Module],
    widths: Iterable[int],
    target: int,
    tolerance: float,
) -> nn.Module:
    best: tuple[int, int, nn.Module] | None = None
    for width in widths:
        model = builder(width)
        candidate = (abs(parameter_count(model) - target), width, model)
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        raise ValueError("At least one width candidate is required.")
    _, width, model = best
    count = parameter_count(model)
    deviation = abs(count - target) / target
    log(
        f"[budget] model={name} width={width} parameters={count:,} "
        f"target={target:,} deviation={100 * deviation:.2f}%"
    )
    if deviation > tolerance:
        raise RuntimeError(
            f"{name}: {count:,} parameters cannot satisfy target {target:,} "
            f"within {100*tolerance:.1f}%."
        )
    return model


def monotonic_width_candidates(
    builder: Callable[[int], nn.Module],
    target: int,
    low: int,
    high: int,
    multiple: int = 1,
) -> list[int]:
    visited: set[int] = set()
    while low <= high:
        middle = ((low + high) // (2 * multiple)) * multiple
        middle = max(multiple, middle)
        if middle in visited:
            break
        visited.add(middle)
        count = parameter_count(builder(middle))
        if count < target:
            low = middle + multiple
        else:
            high = middle - multiple
    center = min(visited, key=lambda width: abs(parameter_count(builder(width)) - target))
    visited.update(
        width
        for width in range(max(multiple, center - 8 * multiple), center + 9 * multiple, multiple)
        if width > 0
    )
    return sorted(visited)


def budgeted_model_2d(
    name: str, in_ch: int, out_ch: int, target: int, tolerance: float
) -> nn.Module:
    builders: dict[str, Callable[[int], nn.Module]] = {
        "Standard MLP (Coord)": lambda w: CoordinateMLP(in_ch, out_ch, hidden=w),
        "Plain ConvNet (No Skip)": lambda w: PlainConvNet(in_ch, out_ch, channels=w),
        "ResNet-2D (Baseline)": lambda w: ResNet2D(in_ch, out_ch, channels=w),
        "DenseNet-2D (Reuse)": lambda w: DenseNet2D(in_ch, out_ch, growth=w),
        "Dilated ResNet-2D": lambda w: ResNet2D(in_ch, out_ch, channels=w, dilated=True),
        "SIREN": lambda w: SIREN2D(in_ch, out_ch, channels=w),
        "Fourier-MLP": lambda w: FourierMLP(in_ch, out_ch, channels=w),
        "WIRE": lambda w: WIRE2D(in_ch, out_ch, channels=w),
        "FNO-2D": lambda w: FNO2D(in_ch, out_ch, channels=w),
        "Spatial RBF-KAN": lambda w: RBFKAN2D(in_ch, out_ch, channels=w),
        "Spatial DS-Net (Ours)": lambda w: SpatialDSNet(in_ch, out_ch, channels=w),
        "ConvGRU (Recurrent)": lambda w: ConvGRU2D(in_ch, out_ch, hidden=w),
    }
    builder = builders[name]
    widths = monotonic_width_candidates(builder, target, 4, 256)
    return closest_model(name, builder, widths, target, tolerance)


def budgeted_vision_model(
    name: str,
    target: int,
    tolerance: float,
    in_ch: int = 1,
    classes: int = 10,
    image_size: int = 28,
) -> nn.Module:
    builders: dict[str, Callable[[int], nn.Module]] = {
        "Standard MLP": lambda w: MLPClassifier(in_ch, classes, hidden=w, image_size=image_size),
        "Plain ConvNet (No Skip)": lambda w: ConvClassifier(in_ch, classes, w, "plain"),
        "ResNet-2D (Baseline)": lambda w: ConvClassifier(in_ch, classes, w, "resnet"),
        "DenseNet-2D": lambda w: ConvClassifier(in_ch, classes, w, "dense"),
        "Dilated ResNet-2D": lambda w: ConvClassifier(in_ch, classes, w, "dilated"),
        "MLP-Mixer Lite": lambda w: MLPMixerLite(in_ch, classes, dim=w, image_size=image_size),
        "ConvNeXt Lite": lambda w: ConvNeXtClassifier(in_ch, classes, channels=w),
        "ViT Lite": lambda w: ViTLite(in_ch, classes, dim=w, image_size=image_size),
        "Spatial RBF-KAN": lambda w: KANClassifier(in_ch, classes, channels=w),
        "SIREN Classification Head": lambda w: SirenClassifier(in_ch, classes, channels=w),
        "Spatial DS-Net (Ours)": lambda w: DSClassifier(in_ch, classes, channels=w),
    }
    widths = range(4, 193, 4) if name == "ViT Lite" else range(4, 193)
    return closest_model(name, builders[name], widths, target, tolerance)


def budgeted_denoiser(name: str, target: int, tolerance: float) -> nn.Module:
    builders: dict[str, Callable[[int], nn.Module]] = {
        "DnCNN": lambda w: DnCNN(channels=w),
        "U-Net": lambda w: UNetLite(channels=w),
        "ConvNeXt Denoiser": lambda w: ConvNeXtDenoiser(channels=w),
        "NAFNet": lambda w: NAFNetLite(channels=w),
        "Restormer": lambda w: RestormerLite(dim=w),
        "Spatial DS-Denoiser (Ours)": lambda w: DSDenoiser(channels=w),
    }
    return closest_model(name, builders[name], range(4, 193), target, tolerance)


def budgeted_model_1d(
    name: str, in_features: int, task: str, target: int, tolerance: float
) -> nn.Module:
    builders: dict[str, Callable[[int], nn.Module]] = {
        "Standard MLP": lambda w: MLP1D(in_features, task, hidden=w),
        "ResNet-1D / TabResNet": lambda w: TabResNet(in_features, task, width=w),
        "FT-Transformer Lite": lambda w: FTTransformerLite(in_features, task, dim=w),
        "TabNet Lite": lambda w: TabNetLite(in_features, task, width=w),
        "TCN / Temporal Conv": lambda w: TCN(in_features, task, channels=w),
        "BiGRU Baseline": lambda w: BiGRU(in_features, task, hidden=w),
        "FNO-1D": lambda w: FNO1D(in_features, task, channels=w),
        "1D RBF-KAN": lambda w: RBFKAN1D(in_features, task, width=w),
        "SIREN-1D": lambda w: SIREN1D(in_features, task, width=w),
        "ConvNeXt-1D Lite": lambda w: ConvNeXt1D(in_features, task, channels=w),
        "Universal DS-Net (Ours)": lambda w: UniversalDSNet(in_features, task, channels=w),
    }
    multiple = 4 if name == "FT-Transformer Lite" else 1
    high = 4096 if name == "TabNet Lite" else 512
    widths = monotonic_width_candidates(builders[name], target, 4, high, multiple)
    return closest_model(name, builders[name], widths, target, tolerance)
