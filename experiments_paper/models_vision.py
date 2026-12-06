from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ds_layers import SpatialDSLayer
from .models_2d import DenseNet2D, PlainConvNet, RBFKAN2D, ResNet2D, SIREN2D, SpatialDSNet


class Classifier(nn.Module):
    def __init__(self, features: nn.Module, channels: int, classes: int = 10):
        super().__init__()
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.features(x)).flatten(1))


class DSClassifier(nn.Module):
    def __init__(self, in_ch: int = 1, classes: int = 10, channels: int = 36):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "conv": nn.Conv2d(channels, channels, 3, padding=1),
                "norm": nn.BatchNorm2d(channels),
                "ds": SpatialDSLayer(channels),
            }) for _ in range(4)
        ])
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.input(x))
        for block in self.blocks:
            update = F.relu(block["norm"](block["conv"](x)))
            x = x + block["ds"](update)
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class ConvClassifier(nn.Module):
    def __init__(self, in_ch: int = 1, classes: int = 10, channels: int = 26, kind: str = "plain"):
        super().__init__()
        if kind == "plain":
            base = PlainConvNet(in_ch, out_ch=channels, channels=channels, layers=6)
        elif kind == "resnet":
            base = ResNet2D(in_ch, out_ch=channels, channels=channels, blocks=4)
        elif kind == "dilated":
            base = ResNet2D(in_ch, out_ch=channels, channels=channels, blocks=4, dilated=True)
        elif kind == "dense":
            base = DenseNet2D(in_ch, out_ch=channels, growth=max(2, channels // 3))
        else:
            raise ValueError(kind)
        self.base = base
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.adaptive_avg_pool2d(self.base(x), 1).flatten(1))


class MLPClassifier(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        classes: int = 10,
        hidden: int = 64,
        image_size: int = 28,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(in_ch * image_size * image_size, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MixerBlock(nn.Module):
    def __init__(self, tokens: int, dim: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.token = nn.Sequential(nn.Linear(tokens, tokens), nn.GELU(), nn.Linear(tokens, tokens))
        self.channel = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.token(self.n1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channel(self.n2(x))


class MLPMixerLite(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        classes: int = 10,
        dim: int = 32,
        image_size: int = 28,
    ):
        super().__init__()
        if image_size % 4:
            raise ValueError("MLP-Mixer requires image_size divisible by patch size 4.")
        tokens = (image_size // 4) ** 2
        self.patch = nn.Conv2d(in_ch, dim, 4, stride=4)
        self.blocks = nn.Sequential(MixerBlock(tokens, dim), MixerBlock(tokens, dim))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch(x).flatten(2).transpose(1, 2)
        return self.head(self.norm(self.blocks(x)).mean(1))


class ConvNeXtBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.BatchNorm2d(channels)
        self.expand = nn.Conv2d(channels, channels * 4, 1)
        self.reduce = nn.Conv2d(channels * 4, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.reduce(F.gelu(self.expand(self.norm(self.depthwise(x)))))


class ConvNeXtClassifier(nn.Module):
    def __init__(self, in_ch: int = 1, classes: int = 10, channels: int = 28):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ConvNeXtBlock(channels) for _ in range(3)])
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.input(x))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


class ViTLite(nn.Module):
    def __init__(
        self,
        in_ch: int = 1,
        classes: int = 10,
        dim: int = 48,
        image_size: int = 28,
    ):
        super().__init__()
        if image_size % 4:
            raise ValueError("ViT requires image_size divisible by patch size 4.")
        tokens = (image_size // 4) ** 2
        self.patch = nn.Conv2d(in_ch, dim, 4, stride=4)
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.position = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)
        self.head = nn.Linear(dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch(x).flatten(2).transpose(1, 2) + self.position
        return self.head(self.encoder(tokens).mean(1))


class KANClassifier(nn.Module):
    def __init__(self, in_ch: int = 1, classes: int = 10, channels: int = 32):
        super().__init__()
        self.features = RBFKAN2D(in_ch, out_ch=channels, channels=channels)
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.adaptive_avg_pool2d(self.features(x), 1).flatten(1))


class SirenClassifier(nn.Module):
    def __init__(self, in_ch: int = 1, classes: int = 10, channels: int = 64):
        super().__init__()
        self.features = SIREN2D(in_ch, out_ch=channels, channels=channels)
        self.head = nn.Linear(channels, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(F.adaptive_avg_pool2d(self.features(x), 1).flatten(1))


VISION_MODELS = (
    "Standard MLP",
    "Plain ConvNet (No Skip)",
    "ResNet-2D (Baseline)",
    "DenseNet-2D",
    "Dilated ResNet-2D",
    "MLP-Mixer Lite",
    "ConvNeXt Lite",
    "ViT Lite",
    "Spatial RBF-KAN",
    "SIREN Classification Head",
    "Spatial DS-Net (Ours)",
)


def make_vision_classifier(
    name: str,
    in_ch: int = 1,
    classes: int = 10,
    image_size: int = 28,
) -> nn.Module:
    factories = {
        "Standard MLP": MLPClassifier,
        "Plain ConvNet (No Skip)": lambda **kw: ConvClassifier(**kw, kind="plain"),
        "ResNet-2D (Baseline)": lambda **kw: ConvClassifier(**kw, kind="resnet"),
        "DenseNet-2D": lambda **kw: ConvClassifier(**kw, kind="dense"),
        "Dilated ResNet-2D": lambda **kw: ConvClassifier(**kw, kind="dilated"),
        "MLP-Mixer Lite": MLPMixerLite,
        "ConvNeXt Lite": ConvNeXtClassifier,
        "ViT Lite": ViTLite,
        "Spatial RBF-KAN": KANClassifier,
        "SIREN Classification Head": SirenClassifier,
        "Spatial DS-Net (Ours)": DSClassifier,
    }
    factory = factories[name]
    if name in {"Standard MLP", "MLP-Mixer Lite", "ViT Lite"}:
        return factory(in_ch=in_ch, classes=classes, image_size=image_size)
    return factory(in_ch=in_ch, classes=classes)


class ResidualDenoiser(nn.Module):
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.forward_features(x)).clamp(0, 1)


class DSDenoiser(ResidualDenoiser):
    def __init__(self, in_ch: int = 3, channels: int = 36):
        super().__init__()
        self.net = SpatialDSNet(in_ch, out_ch=in_ch, channels=channels)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DnCNN(ResidualDenoiser):
    def __init__(self, in_ch: int = 3, channels: int = 32, depth: int = 10):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv2d(in_ch, channels, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU()]
        layers.append(nn.Conv2d(channels, in_ch, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetLite(nn.Module):
    def __init__(self, in_ch: int = 3, channels: int = 16):
        super().__init__()
        self.e1 = nn.Sequential(nn.Conv2d(in_ch, channels, 3, padding=1), nn.ReLU())
        self.e2 = nn.Sequential(nn.Conv2d(channels, channels * 2, 3, padding=1), nn.ReLU())
        self.mid = nn.Sequential(nn.Conv2d(channels * 2, channels * 2, 3, padding=1), nn.ReLU())
        self.d1 = nn.Conv2d(channels * 3, channels, 3, padding=1)
        self.out = nn.Conv2d(channels, in_ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.avg_pool2d(e1, 2))
        mid = self.mid(e2)
        up = F.interpolate(mid, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        noise = self.out(F.relu(self.d1(torch.cat([up, e1], 1))))
        return (x - noise).clamp(0, 1)


class ConvNeXtDenoiser(ResidualDenoiser):
    def __init__(self, in_ch: int = 3, channels: int = 28):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[ConvNeXtBlock(channels) for _ in range(3)])
        self.output = nn.Conv2d(channels, in_ch, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(x)))


class NAFBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.expand = nn.Conv2d(channels, channels * 2, 1)
        self.depthwise = nn.Conv2d(channels * 2, channels * 2, 3, padding=1, groups=channels * 2)
        self.reduce = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.depthwise(self.expand(self.norm(x))).chunk(2, 1)
        return x + self.reduce(a * b)


class NAFNetLite(ResidualDenoiser):
    def __init__(self, in_ch: int = 3, channels: int = 32):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.Sequential(*[NAFBlock(channels) for _ in range(4)])
        self.output = nn.Conv2d(channels, in_ch, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(x)))


class RestormerLite(ResidualDenoiser):
    def __init__(self, in_ch: int = 3, dim: int = 32):
        super().__init__()
        self.input = nn.Conv2d(in_ch, dim, 3, padding=1)
        # Restormer-style transposed attention operates over channels, avoiding
        # quadratic H*W token attention at image resolution.
        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3)
        self.project = nn.Conv2d(dim, dim, 1)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1), nn.GELU(),
            nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2),
            nn.GELU(), nn.Conv2d(dim * 2, dim, 1),
        )
        self.output = nn.Conv2d(dim, in_ch, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.input(x)
        batch, channels, height, width = feat.shape
        q, k, v = self.qkv_dw(self.qkv(feat)).chunk(3, 1)
        q = F.normalize(q.flatten(2), dim=-1)
        k = F.normalize(k.flatten(2), dim=-1)
        attention = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(height * width), dim=-1)
        attended = (attention @ v.flatten(2)).reshape(batch, channels, height, width)
        feat = feat + self.project(attended)
        return self.output(feat + self.ffn(feat))


DENOISERS = (
    "DnCNN",
    "U-Net",
    "ConvNeXt Denoiser",
    "NAFNet",
    "Restormer",
    "Spatial DS-Denoiser (Ours)",
)


def make_denoiser(name: str) -> nn.Module:
    factories = {
        "DnCNN": DnCNN,
        "U-Net": UNetLite,
        "ConvNeXt Denoiser": ConvNeXtDenoiser,
        "NAFNet": NAFNetLite,
        "Restormer": RestormerLite,
        "Spatial DS-Denoiser (Ours)": DSDenoiser,
    }
    return factories[name]()
