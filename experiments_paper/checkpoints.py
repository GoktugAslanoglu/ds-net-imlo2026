from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch


def _safe_component(value: str) -> str:
    component = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    if not component:
        raise ValueError(f"Cannot create a checkpoint path from {value!r}.")
    return component


def classifier_checkpoint_path(
    output_dir: str | Path,
    experiment: str,
    dataset: str,
    model: str,
    seed: int,
) -> Path:
    return (
        Path(output_dir)
        / experiment
        / "checkpoints"
        / _safe_component(dataset)
        / _safe_component(model)
        / f"seed_{seed}.pt"
    )


def save_classifier_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    metadata: dict[str, Any],
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    torch.save({"state_dict": state_dict, "metadata": metadata}, destination)
    return destination


def load_classifier_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
) -> dict[str, Any]:
    source = Path(path)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid classifier checkpoint: {source}")
    model.load_state_dict(payload["state_dict"], strict=True)
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid checkpoint metadata: {source}")
    return metadata
