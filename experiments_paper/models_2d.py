from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ds_layers import SpatialDSLayer


class DSBlock(nn.Module):
    def __init__(self, channels: int, **ds_kwargs):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm = nn.BatchNorm2d(channels)
        self.ds = SpatialDSLayer(channels, **ds_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.ds(F.relu(self.norm(self.conv(x))))


class SpatialDSNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, channels: int = 36, blocks: int = 4, **ds_kwargs):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.ModuleList([DSBlock(channels, **ds_kwargs) for _ in range(blocks)])
        self.output = nn.Conv2d(channels, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.input(x))
        for block in self.blocks:
            x = block(x)
        return self.output(x)


class ResBlock(nn.Module):
    def __init__(self, channels: int, dilated: bool = False):
        super().__init__()
        dilation = 2 if dilated else 1
        self.c1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.n1 = nn.BatchNorm2d(channels)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.n2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.n2(self.c2(F.relu(self.n1(self.c1(x))))))


class ResNet2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, channels: int = 26, blocks: int = 4, dilated: bool = False):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(channels, dilated) for _ in range(blocks)])
        self.output = nn.Conv2d(channels, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.input(x))
        for block in self.blocks:
            x = block(x)
        return self.output(x)


class CoordinateMLP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 1), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 1), nn.ReLU(),
            nn.Conv2d(hidden, hidden, 1), nn.ReLU(),
            nn.Conv2d(hidden, out_ch, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PlainConvNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, channels: int = 26, layers: int = 8):
        super().__init__()
        modules: list[nn.Module] = [
            nn.Conv2d(in_ch, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU()
        ]
        for _ in range(layers - 2):
            modules.extend([
                nn.Conv2d(channels, channels, 3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
            ])
        modules.append(nn.Conv2d(channels, out_ch, 1))
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DenseLayer(nn.Module):
    def __init__(self, in_channels: int, growth: int = 12):
        super().__init__()
        self.norm = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, growth, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, F.relu(self.conv(self.norm(x)))], dim=1)


class DenseNet2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, growth: int = 12, layers: int = 6):
        super().__init__()
        self.input = nn.Conv2d(in_ch, 24, 3, padding=1)
        current = 24
        dense = []
        for _ in range(layers):
            dense.append(DenseLayer(current, growth))
            current += growth
        self.dense = nn.Sequential(*dense)
        self.output = nn.Conv2d(current, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.dense(F.relu(self.input(x))))


class SirenLayer(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, first: bool = False, w0: float = 30.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.w0 = w0
        bound = 1 / in_ch if first else math.sqrt(6 / in_ch) / w0
        nn.init.uniform_(self.conv.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.w0 * self.conv(x))


class SIREN2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, channels: int = 112):
        super().__init__()
        self.net = nn.Sequential(
            SirenLayer(in_ch, channels, True, 30.0),
            SirenLayer(channels, channels, False, 1.0),
            SirenLayer(channels, channels, False, 1.0),
        )
        self.output = nn.Conv2d(channels, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.net(x))


class WireLayer(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, first: bool = False, w0: float = 15.0, s0: float = 10.0):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)
        self.w0, self.s0 = w0, s0
        bound = 1 / in_ch if first else math.sqrt(6 / in_ch) / w0
        nn.init.uniform_(self.conv.weight, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.conv(x)
        return torch.cos(self.w0 * z) * torch.exp(-self.s0 * z.square())


class WIRE2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, channels: int = 112):
        super().__init__()
        self.net = nn.Sequential(
            WireLayer(in_ch, channels, True),
            WireLayer(channels, channels),
            WireLayer(channels, channels),
        )
        self.output = nn.Conv2d(channels, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.net(x))


class FourierMLP(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, mapping: int = 32, channels: int = 110):
        super().__init__()
        self.register_buffer("B", torch.randn(in_ch, mapping) * 5.0)
        self.net = nn.Sequential(
            nn.Conv2d(mapping * 2, channels, 1), nn.ReLU(),
            nn.Conv2d(channels, channels, 1), nn.ReLU(),
            nn.Conv2d(channels, channels, 1), nn.ReLU(),
            nn.Conv2d(channels, out_ch, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected = 2 * math.pi * (x.permute(0, 2, 3, 1) @ self.B)
        features = torch.cat([projected.sin(), projected.cos()], dim=-1).permute(0, 3, 1, 2)
        return self.net(features)


class SpectralConv2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes: int = 6):
        super().__init__()
        self.in_ch, self.out_ch, self.modes = in_ch, out_ch, modes
        scale = 1 / (in_ch * out_ch)
        shape = (in_ch, out_ch, modes, modes)
        self.w1 = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        modes_x = min(self.modes, height // 2)
        modes_y = min(self.modes, width // 2 + 1)
        spectrum = torch.fft.rfft2(x)
        output = torch.zeros(
            batch, self.out_ch, height, width // 2 + 1, device=x.device, dtype=torch.cfloat
        )
        output[:, :, :modes_x, :modes_y] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[:, :, :modes_x, :modes_y], self.w1[:, :, :modes_x, :modes_y]
        )
        output[:, :, -modes_x:, :modes_y] = torch.einsum(
            "bixy,ioxy->boxy", spectrum[:, :, -modes_x:, :modes_y], self.w2[:, :, :modes_x, :modes_y]
        )
        return torch.fft.irfft2(output, s=(height, width))


class FNOBlock(nn.Module):
    def __init__(self, channels: int, modes: int = 6):
        super().__init__()
        self.spectral = SpectralConv2D(channels, channels, modes)
        self.bypass = nn.Conv2d(channels, channels, 1)
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.norm(self.spectral(x) + self.bypass(x)))


class FNO2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, channels: int = 18, blocks: int = 2, modes: int = 6):
        super().__init__()
        self.input = nn.Conv2d(in_ch, channels, 1)
        self.blocks = nn.ModuleList([FNOBlock(channels, modes) for _ in range(blocks)])
        self.output = nn.Conv2d(channels, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.input(x))
        for block in self.blocks:
            x = block(x)
        return self.output(x)


class RBFKANLayer2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, grids: int = 5):
        super().__init__()
        self.register_buffer("grid", torch.linspace(-2, 2, grids))
        self.sigma = 4 / (grids - 1)
        self.spline = nn.Parameter(torch.randn(out_ch, in_ch, grids) / math.sqrt(in_ch * grids))
        self.base = nn.Parameter(torch.randn(out_ch, in_ch, 1, 1) / math.sqrt(in_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.conv2d(F.silu(x), self.base)
        rbf = torch.exp(-((x.unsqueeze(-1) - self.grid) / self.sigma).square())
        return base + torch.einsum("bchwg,ocg->bohw", rbf, self.spline)


class RBFKAN2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int = 1, channels: int = 58):
        super().__init__()
        self.l1 = RBFKANLayer2D(in_ch, channels)
        self.l2 = RBFKANLayer2D(channels, channels)
        self.l3 = RBFKANLayer2D(channels, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l3(self.l2(self.l1(x)))


class ConvGRU2D(nn.Module):
    """Recurrent baseline over the first spatial dimension (time)."""

    def __init__(self, in_ch: int, out_ch: int = 1, hidden: int = 48):
        super().__init__()
        self.gates = nn.Conv2d(in_ch + hidden, hidden * 2, (1, 3), padding=(0, 1))
        self.candidate = nn.Conv2d(in_ch + hidden, hidden, (1, 3), padding=(0, 1))
        self.output = nn.Conv2d(hidden, out_ch, 1)
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, steps, width = x.shape
        state = torch.zeros(batch, self.hidden, 1, width, device=x.device, dtype=x.dtype)
        states = []
        for step in range(steps):
            current = x[:, :, step : step + 1]
            reset, update = self.gates(torch.cat([current, state], 1)).sigmoid().chunk(2, 1)
            candidate = torch.tanh(self.candidate(torch.cat([current, reset * state], 1)))
            state = (1 - update) * state + update * candidate
            states.append(state)
        return self.output(torch.cat(states, dim=2))


MODEL_NAMES_2D = (
    "Standard MLP (Coord)",
    "Plain ConvNet (No Skip)",
    "ResNet-2D (Baseline)",
    "DenseNet-2D (Reuse)",
    "Dilated ResNet-2D",
    "SIREN",
    "Fourier-MLP",
    "WIRE",
    "FNO-2D",
    "Spatial RBF-KAN",
    "Spatial DS-Net (Ours)",
)


def make_model_2d(name: str, in_ch: int, out_ch: int = 1, **kwargs) -> nn.Module:
    factories = {
        "Standard MLP (Coord)": CoordinateMLP,
        "Plain ConvNet (No Skip)": PlainConvNet,
        "ResNet-2D (Baseline)": ResNet2D,
        "DenseNet-2D (Reuse)": DenseNet2D,
        "Dilated ResNet-2D": lambda **kw: ResNet2D(**kw, dilated=True),
        "SIREN": SIREN2D,
        "Fourier-MLP": FourierMLP,
        "WIRE": WIRE2D,
        "FNO-2D": FNO2D,
        "Spatial RBF-KAN": RBFKAN2D,
        "Spatial DS-Net (Ours)": SpatialDSNet,
        "ConvGRU (Recurrent)": ConvGRU2D,
    }
    if name not in factories:
        raise KeyError(name)
    return factories[name](in_ch=in_ch, out_ch=out_ch, **kwargs)

