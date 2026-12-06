from __future__ import annotations

import torch
import torch.nn as nn

from .ds_layers import SpatialDSLayer

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _ds_width_kernel(
        inputs,
        outputs,
        gate,
        scale,
        beta_pointer,
        channels: tl.constexpr,
        height: tl.constexpr,
        width: tl.constexpr,
        block_width: tl.constexpr,
    ):
        row = tl.program_id(0)
        channel = (row // height) % channels
        offsets = tl.arange(0, block_width)
        mask = offsets < width
        indices = row * width + offsets
        values = tl.load(inputs + indices, mask=mask, other=0.0).to(tl.float32)
        gate_value = 1.0 / (1.0 + tl.exp(-tl.load(gate + channel).to(tl.float32)))
        scale_value = tl.load(scale + channel).to(tl.float32)
        beta = tl.load(beta_pointer).to(tl.float32)
        leveled = beta * values * gate_value

        positive_max = tl.max(tl.where(mask, leveled, -float("inf")), axis=0)
        positive_sum = tl.sum(tl.where(mask, tl.exp(leveled - positive_max), 0.0), axis=0)
        soft_sup = (positive_max + tl.log(positive_sum)) / beta

        negative = -leveled
        negative_max = tl.max(tl.where(mask, negative, -float("inf")), axis=0)
        negative_sum = tl.sum(tl.where(mask, tl.exp(negative - negative_max), 0.0), axis=0)
        soft_inf = -(negative_max + tl.log(negative_sum)) / beta

        midpoint = 0.5 * (soft_sup + soft_inf)
        tl.store(outputs + indices, values - scale_value * midpoint, mask=mask)


    @triton.jit
    def _ds_height_kernel(
        inputs,
        outputs,
        gate,
        scale,
        beta_pointer,
        channels: tl.constexpr,
        height: tl.constexpr,
        width: tl.constexpr,
        block_height: tl.constexpr,
    ):
        row = tl.program_id(0)
        column = row % width
        batch_channel = row // width
        channel = batch_channel % channels
        offsets = tl.arange(0, block_height)
        mask = offsets < height
        base = batch_channel * height * width + column
        indices = base + offsets * width
        values = tl.load(inputs + indices, mask=mask, other=0.0).to(tl.float32)
        gate_value = 1.0 / (1.0 + tl.exp(-tl.load(gate + channel).to(tl.float32)))
        scale_value = tl.load(scale + channel).to(tl.float32)
        beta = tl.load(beta_pointer).to(tl.float32)
        leveled = beta * values * gate_value

        positive_max = tl.max(tl.where(mask, leveled, -float("inf")), axis=0)
        positive_sum = tl.sum(tl.where(mask, tl.exp(leveled - positive_max), 0.0), axis=0)
        soft_sup = (positive_max + tl.log(positive_sum)) / beta

        negative = -leveled
        negative_max = tl.max(tl.where(mask, negative, -float("inf")), axis=0)
        negative_sum = tl.sum(tl.where(mask, tl.exp(negative - negative_max), 0.0), axis=0)
        soft_inf = -(negative_max + tl.log(negative_sum)) / beta

        midpoint = 0.5 * (soft_sup + soft_inf)
        tl.store(outputs + indices, values - scale_value * midpoint, mask=mask)


def triton_available() -> bool:
    return triton is not None and torch.cuda.is_available()


def fused_spatial_ds(inputs: torch.Tensor, layer: SpatialDSLayer) -> torch.Tensor:
    if not triton_available():
        raise RuntimeError("Fused DS inference requires CUDA and the Triton package.")
    if inputs.device.type != "cuda" or inputs.ndim != 4:
        raise ValueError("Fused DS expects a CUDA BCHW tensor.")
    if layer.simultaneous or layer.order != "xy":
        raise ValueError("Fused DS currently implements the paper model's sequential xy order.")
    if torch.is_grad_enabled():
        raise RuntimeError("Fused DS is inference-only; call it under torch.inference_mode().")
    inputs = inputs.contiguous()
    batch, channels, height, width = inputs.shape
    after_width = torch.empty_like(inputs)
    outputs = torch.empty_like(inputs)
    beta = layer.envelope.beta.detach().to(device=inputs.device, dtype=torch.float32).contiguous()
    block_width = triton.next_power_of_2(width)
    block_height = triton.next_power_of_2(height)
    _ds_width_kernel[(batch * channels * height,)](
        inputs,
        after_width,
        layer.gate_x,
        layer.scale_x,
        beta,
        channels=channels,
        height=height,
        width=width,
        block_width=block_width,
    )
    _ds_height_kernel[(batch * channels * width,)](
        after_width,
        outputs,
        layer.gate_y,
        layer.scale_y,
        beta,
        channels=channels,
        height=height,
        width=width,
        block_height=block_height,
    )
    return outputs


class FusedSpatialDSInference(nn.Module):
    """Inference-only wrapper retaining the source layer's trained parameters."""

    def __init__(self, source: SpatialDSLayer):
        super().__init__()
        self.source = source

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return fused_spatial_ds(inputs, self.source)


def inject_fused_ds(module: nn.Module) -> nn.Module:
    """Replace every SpatialDSLayer recursively; intended only for Exp 10."""
    for name, child in list(module.named_children()):
        if isinstance(child, SpatialDSLayer):
            setattr(module, name, FusedSpatialDSInference(child))
        else:
            inject_fused_ds(child)
    return module
