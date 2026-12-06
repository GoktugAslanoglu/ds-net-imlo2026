from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftEnvelope(nn.Module):
    """Stable differentiable midpoint of the soft supremum and infimum."""

    def __init__(self, beta: float = 15.0, learnable: bool = True, beta_min: float = 0.25):
        super().__init__()
        self.beta_min = beta_min
        raw = torch.log(torch.expm1(torch.tensor(beta - beta_min)))
        if learnable:
            self.raw_beta = nn.Parameter(raw)
        else:
            self.register_buffer("raw_beta", raw)

    @property
    def beta(self) -> torch.Tensor:
        return self.beta_min + F.softplus(self.raw_beta)

    def forward(self, residual: torch.Tensor, dim: int) -> torch.Tensor:
        beta = self.beta.to(dtype=residual.dtype)
        soft_sup = torch.logsumexp(beta * residual, dim=dim, keepdim=True) / beta
        soft_inf = -torch.logsumexp(-beta * residual, dim=dim, keepdim=True) / beta
        return 0.5 * (soft_sup + soft_inf)


class SpatialDSLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        beta: float = 15.0,
        learnable_beta: bool = True,
        gating: bool = True,
        scaling: bool = True,
        order: str = "xy",
        simultaneous: bool = False,
    ):
        super().__init__()
        if order not in {"xy", "yx"}:
            raise ValueError("order must be 'xy' or 'yx'")
        self.envelope = SoftEnvelope(beta, learnable_beta)
        self.order = order
        self.simultaneous = simultaneous
        gate_shape = (1, channels, 1, 1)
        if gating:
            self.gate_x = nn.Parameter(torch.zeros(gate_shape))
            self.gate_y = nn.Parameter(torch.zeros(gate_shape))
        else:
            self.register_buffer("gate_x", torch.full(gate_shape, 20.0))
            self.register_buffer("gate_y", torch.full(gate_shape, 20.0))
        if scaling:
            self.scale_x = nn.Parameter(torch.ones(1, channels, 1, 1))
            self.scale_y = nn.Parameter(torch.ones(1, channels, 1, 1))
        else:
            self.register_buffer("scale_x", torch.ones(1, channels, 1, 1))
            self.register_buffer("scale_y", torch.ones(1, channels, 1, 1))

    def _level(self, residual: torch.Tensor, axis: str) -> torch.Tensor:
        if axis == "x":
            midpoint = self.envelope(residual * torch.sigmoid(self.gate_x), dim=-1)
            return residual - self.scale_x * midpoint
        midpoint = self.envelope(residual * torch.sigmoid(self.gate_y), dim=-2)
        return residual - self.scale_y * midpoint

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        if self.simultaneous:
            x_mid = self.envelope(residual * torch.sigmoid(self.gate_x), dim=-1)
            y_mid = self.envelope(residual * torch.sigmoid(self.gate_y), dim=-2)
            return residual - 0.5 * (self.scale_x * x_mid + self.scale_y * y_mid)
        first, second = tuple(self.order)
        return self._level(self._level(residual, first), second)


class SequenceDSLayer(nn.Module):
    """DS leveling after a learned 1D-to-grid embedding.

    This is intentionally not called a pairwise-interaction matrix: reshaping and
    interpolation do not create mathematical pairwise feature interactions.
    """

    def __init__(self, channels: int, grid_size: int = 8, beta: float = 15.0):
        super().__init__()
        self.grid_size = grid_size
        self.spatial = SpatialDSLayer(channels, beta=beta)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        batch, channels, length = sequence.shape
        target_length = self.grid_size**2
        resized = F.interpolate(sequence, size=target_length, mode="linear", align_corners=False)
        grid = resized.reshape(batch, channels, self.grid_size, self.grid_size)
        leveled = self.spatial(grid).reshape(batch, channels, target_length)
        return F.interpolate(leveled, size=length, mode="linear", align_corners=False)

