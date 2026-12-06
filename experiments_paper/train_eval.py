from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .core import cvar, log, quantile, regression_hybrid_loss


def _report_epoch(epoch: int, epochs: int, loss: torch.Tensor) -> None:
    interval = max(1, epochs // 10)
    if epoch == 0 or (epoch + 1) % interval == 0 or epoch + 1 == epochs:
        log(f"[train] epoch={epoch + 1}/{epochs} last_batch_loss={loss.detach().item():.6f}")


def train_regressor(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float = 1.5e-3,
    loss_name: str = "hybrid",
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    model.train()
    for epoch in range(epochs):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            prediction = model(inputs)
            loss = (
                regression_hybrid_loss(prediction, targets)
                if loss_name == "hybrid"
                else F.mse_loss(prediction, targets)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        _report_epoch(epoch, epochs, loss)


def evaluate_regressor(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_inverse: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, float]:
    squared, absolute, sample_maxima, targets_all = [], [], [], []
    model.eval()
    with torch.inference_mode():
        for inputs, targets in loader:
            prediction = model(inputs.to(device)).cpu().numpy()
            target = targets.numpy()
            if target_inverse is not None:
                prediction = target_inverse(prediction)
                target = target_inverse(target)
            error = prediction - target
            squared.append(error.reshape(len(error), -1) ** 2)
            absolute.append(np.abs(error).reshape(len(error), -1))
            sample_maxima.extend(np.abs(error).reshape(len(error), -1).max(axis=1))
            targets_all.append(target.reshape(len(target), -1))
    squared_array = np.concatenate(squared).reshape(-1)
    absolute_array = np.concatenate(absolute).reshape(-1)
    maxima = np.asarray(sample_maxima)
    target_array = np.concatenate(targets_all).reshape(-1)
    return {
        "mse": float(squared_array.mean()),
        "mae": float(absolute_array.mean()),
        "relative_l2": float(np.sqrt(squared_array.sum()) / max(np.linalg.norm(target_array), 1e-12)),
        "sample_linf_mean": float(maxima.mean()),
        "sample_linf_q95": quantile(maxima, 0.95),
        "sample_linf_q99": quantile(maxima, 0.99),
        "sample_linf_cvar95": cvar(maxima, 0.95),
        "global_linf": float(maxima.max()),
    }


def train_classifier(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    class_weights: torch.Tensor | None = None,
    learning_rate: float = 1.5e-3,
    label_smoothing: float = 0.0,
    cosine_decay: bool = False,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if cosine_decay
        else None
    )
    weights = class_weights.to(device) if class_weights is not None else None
    model.train()
    for epoch in range(epochs):
        for batch in loader:
            inputs, targets = batch[0].to(device), batch[-1].to(device)
            loss = F.cross_entropy(
                model(inputs), targets, weight=weights, label_smoothing=label_smoothing
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        _report_epoch(epoch, epochs, loss)
        if scheduler is not None:
            scheduler.step()


def expected_calibration_error(probabilities: torch.Tensor, targets: torch.Tensor, bins: int = 15) -> float:
    confidence, prediction = probabilities.max(1)
    edges = torch.linspace(0, 1, bins + 1, device=probabilities.device)
    result = torch.zeros((), device=probabilities.device)
    for low, high in zip(edges[:-1], edges[1:]):
        selected = (confidence > low) & (confidence <= high)
        if selected.any():
            result += selected.float().mean() * (
                prediction[selected].eq(targets[selected]).float().mean() - confidence[selected].mean()
            ).abs()
    return float(result)


def _classification_metrics(logits: torch.Tensor, targets: torch.Tensor, prefix: str) -> dict[str, float]:
    probabilities = logits.softmax(1)
    losses = F.cross_entropy(logits, targets, reduction="none").cpu().numpy()
    accuracy = logits.argmax(1).eq(targets).float().mean().item()
    one_hot = F.one_hot(targets, logits.shape[1]).float()
    return {
        f"{prefix}_accuracy": 100 * accuracy,
        f"{prefix}_nll": float(losses.mean()),
        f"{prefix}_brier": float((probabilities - one_hot).square().sum(1).mean()),
        f"{prefix}_ece": expected_calibration_error(probabilities, targets),
        f"{prefix}_loss_q95": quantile(losses, 0.95),
        f"{prefix}_loss_q99": quantile(losses, 0.99),
        f"{prefix}_loss_cvar95": cvar(losses, 0.95),
        f"{prefix}_loss_max": float(losses.max()),
    }


def evaluate_clean_and_corrupted_classifier(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    clean_logits, corrupt_logits, labels = [], [], []
    model.eval()
    with torch.inference_mode():
        for clean, corrupted, target in loader:
            clean_logits.append(model(clean.to(device)).cpu())
            corrupt_logits.append(model(corrupted.to(device)).cpu())
            labels.append(target)
    targets = torch.cat(labels)
    return {
        **_classification_metrics(torch.cat(clean_logits), targets, "clean"),
        **_classification_metrics(torch.cat(corrupt_logits), targets, "corrupt"),
    }


def evaluate_classifier(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    logits, labels = [], []
    model.eval()
    with torch.inference_mode():
        for inputs, target in loader:
            logits.append(model(inputs.to(device)).cpu())
            labels.append(target)
    return _classification_metrics(torch.cat(logits), torch.cat(labels), "test")


def train_denoiser(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float = 1.5e-3,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    model.train()
    for epoch in range(epochs):
        for noisy, clean in loader:
            noisy, clean = noisy.to(device), clean.to(device)
            loss = regression_hybrid_loss(model(noisy), clean, gamma=0.30)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        _report_epoch(epoch, epochs, loss)


def evaluate_denoiser(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    squared, absolute, maxima = [], [], []
    model.eval()
    with torch.inference_mode():
        for noisy, clean in loader:
            restored = model(noisy.to(device)).cpu()
            error = restored - clean
            squared.append(error.square().flatten(1))
            absolute.append(error.abs().flatten(1))
            maxima.extend(error.abs().flatten(1).max(1).values.numpy())
    mse = float(torch.cat(squared).mean())
    mae = float(torch.cat(absolute).mean())
    maxima_array = np.asarray(maxima)
    return {
        "psnr": 10 * math.log10(1 / max(mse, 1e-12)),
        "mse": mse,
        "mae": mae,
        "sample_linf_mean": float(maxima_array.mean()),
        "sample_linf_q95": quantile(maxima_array, 0.95),
        "sample_linf_q99": quantile(maxima_array, 0.99),
        "sample_linf_cvar95": cvar(maxima_array, 0.95),
        "global_linf": float(maxima_array.max()),
    }
