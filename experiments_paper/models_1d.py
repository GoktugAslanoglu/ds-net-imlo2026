from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ds_layers import SequenceDSLayer


def output_dim(task: str) -> int:
    return 1 if task == "regression" else 2


class MLP1D(nn.Module):
    def __init__(self, in_features: int, task: str, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, output_dim(task)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualMLPBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
        self.norm = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(x + self.net(x)))


class TabResNet(nn.Module):
    def __init__(self, in_features: int, task: str, width: int = 64):
        super().__init__()
        self.input = nn.Linear(in_features, width)
        self.blocks = nn.Sequential(*[ResidualMLPBlock(width) for _ in range(3)])
        self.output = nn.Linear(width, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(F.relu(self.input(x))))


class FTTransformerLite(nn.Module):
    def __init__(self, in_features: int, task: str, dim: int = 48):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_features, dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(in_features, dim))
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        layer = nn.TransformerEncoderLayer(dim, 4, dim * 2, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.output = nn.Linear(dim, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls.expand(x.shape[0], -1, -1)
        return self.output(self.encoder(torch.cat([cls, tokens], 1))[:, 0])


class TabNetLite(nn.Module):
    def __init__(self, in_features: int, task: str, width: int = 64):
        super().__init__()
        self.mask1 = nn.Linear(in_features, in_features)
        self.mask2 = nn.Linear(width, in_features)
        self.feature1 = nn.Linear(in_features, width)
        self.feature2 = nn.Linear(in_features, width)
        self.output = nn.Linear(width * 2, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask1 = torch.softmax(self.mask1(x), dim=-1)
        f1 = F.relu(self.feature1(mask1 * x))
        mask2 = torch.softmax(self.mask2(f1), dim=-1)
        f2 = F.relu(self.feature2(mask2 * x))
        return self.output(torch.cat([f1, f2], -1))


class TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.norm1, self.norm2 = nn.BatchNorm1d(channels), nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = F.relu(self.norm1(self.conv1(x)))
        return F.relu(x + self.norm2(self.conv2(update)))


class TCN(nn.Module):
    def __init__(self, in_features: int, task: str, channels: int = 32):
        super().__init__()
        self.input = nn.Conv1d(1, channels, 1)
        self.blocks = nn.Sequential(*[TCNBlock(channels, 2**i) for i in range(3)])
        self.output = nn.Linear(channels, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(x.unsqueeze(1))).mean(-1))


class BiGRU(nn.Module):
    def __init__(self, in_features: int, task: str, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(1, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.output = nn.Linear(hidden * 2, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.gru(x.unsqueeze(-1))
        return self.output(sequence.mean(1))


class SpectralConv1D(nn.Module):
    def __init__(self, channels: int, modes: int = 12):
        super().__init__()
        self.modes = modes
        self.weight = nn.Parameter(
            torch.randn(channels, channels, modes, dtype=torch.cfloat) / channels**2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spectrum = torch.fft.rfft(x)
        modes = min(self.modes, spectrum.shape[-1])
        output = torch.zeros_like(spectrum)
        output[:, :, :modes] = torch.einsum(
            "bim,iom->bom", spectrum[:, :, :modes], self.weight[:, :, :modes]
        )
        return torch.fft.irfft(output, n=x.shape[-1])


class FNO1D(nn.Module):
    def __init__(self, in_features: int, task: str, channels: int = 32):
        super().__init__()
        self.input = nn.Conv1d(1, channels, 1)
        self.spectral = nn.ModuleList([SpectralConv1D(channels) for _ in range(3)])
        self.bypass = nn.ModuleList([nn.Conv1d(channels, channels, 1) for _ in range(3)])
        self.output = nn.Linear(channels, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input(x.unsqueeze(1))
        for spectral, bypass in zip(self.spectral, self.bypass):
            x = F.relu(spectral(x) + bypass(x))
        return self.output(x.mean(-1))


class RBFKANLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, grids: int = 5):
        super().__init__()
        self.register_buffer("grid", torch.linspace(-2, 2, grids))
        self.weight = nn.Parameter(torch.randn(out_features, in_features, grids) / math.sqrt(in_features * grids))
        self.base = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rbf = torch.exp(-((x.unsqueeze(-1) - self.grid) ** 2))
        return self.base(F.silu(x)) + torch.einsum("big,oig->bo", rbf, self.weight)


class RBFKAN1D(nn.Module):
    def __init__(self, in_features: int, task: str, width: int = 64):
        super().__init__()
        self.l1 = RBFKANLinear(in_features, width)
        self.l2 = RBFKANLinear(width, width)
        self.l3 = RBFKANLinear(width, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l3(F.silu(self.l2(F.silu(self.l1(x)))))


class SineLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, w0: float):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.w0 = w0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * self.linear(x))


class SIREN1D(nn.Module):
    def __init__(self, in_features: int, task: str, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            SineLinear(in_features, width, 30.0),
            SineLinear(width, width, 1.0),
            nn.Linear(width, output_dim(task)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvNeXt1DBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = nn.Conv1d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.BatchNorm1d(channels)
        self.expand = nn.Conv1d(channels, channels * 4, 1)
        self.reduce = nn.Conv1d(channels * 4, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.reduce(F.gelu(self.expand(self.norm(self.depthwise(x)))))


class ConvNeXt1D(nn.Module):
    def __init__(self, in_features: int, task: str, channels: int = 32):
        super().__init__()
        self.input = nn.Conv1d(1, channels, 1)
        self.blocks = nn.Sequential(*[ConvNeXt1DBlock(channels) for _ in range(3)])
        self.output = nn.Linear(channels, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(x.unsqueeze(1))).mean(-1))


class UniversalDSNet(nn.Module):
    def __init__(self, in_features: int, task: str, channels: int = 32):
        super().__init__()
        self.input = nn.Conv1d(1, channels, 1)
        self.conv = nn.ModuleList([nn.Conv1d(channels, channels, 3, padding=1) for _ in range(3)])
        self.ds = nn.ModuleList([SequenceDSLayer(channels) for _ in range(3)])
        self.output = nn.Linear(channels, output_dim(task))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.input(x.unsqueeze(1)))
        for conv, ds in zip(self.conv, self.ds):
            x = x + ds(F.relu(conv(x)))
        return self.output(x.mean(-1))


MODELS_1D = (
    "Standard MLP",
    "ResNet-1D / TabResNet",
    "FT-Transformer Lite",
    "TabNet Lite",
    "TCN / Temporal Conv",
    "BiGRU Baseline",
    "FNO-1D",
    "1D RBF-KAN",
    "SIREN-1D",
    "ConvNeXt-1D Lite",
    "Universal DS-Net (Ours)",
)


def make_model_1d(name: str, in_features: int, task: str) -> nn.Module:
    factories = {
        "Standard MLP": MLP1D,
        "ResNet-1D / TabResNet": TabResNet,
        "FT-Transformer Lite": FTTransformerLite,
        "TabNet Lite": TabNetLite,
        "TCN / Temporal Conv": TCN,
        "BiGRU Baseline": BiGRU,
        "FNO-1D": FNO1D,
        "1D RBF-KAN": RBFKAN1D,
        "SIREN-1D": SIREN1D,
        "ConvNeXt-1D Lite": ConvNeXt1D,
        "Universal DS-Net (Ours)": UniversalDSNet,
    }
    return factories[name](in_features=in_features, task=task)

