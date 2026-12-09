from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=-1)
    return float((preds == targets).float().mean().item())


@torch.no_grad()
def compute_weight_l2_norm(model: nn.Module) -> float:
    sq_sum = 0.0
    for param in model.parameters():
        sq_sum += float(param.detach().pow(2).sum().item())
    return float(np.sqrt(sq_sum))


def compute_grad_norm(model: nn.Module) -> float:
    sq_sum = 0.0
    for param in model.parameters():
        if param.grad is not None:
            sq_sum += float(param.grad.detach().pow(2).sum().item())
    return float(np.sqrt(sq_sum))


def steps_to_threshold(
    history: List[Dict[str, Any]],
    metric_key: str,
    threshold: float,
) -> Optional[int]:
    for row in history:
        if float(row[metric_key]) >= threshold:
            return int(row["step"])
    return None


def compute_slingshot_metrics(
    history: List[Dict[str, Any]],
    grok_val_threshold: float = 0.95,
    grad_spike_threshold: float = 20.0,
) -> Dict[str, Any]:
    """
    Compute post-grokking slingshot instability metrics strictly after the first
    evaluation step where val_acc >= grok_val_threshold (T_grok).
    """
    t_grok = steps_to_threshold(history, "val_acc", grok_val_threshold)
    if t_grok is None:
        return {
            "max_post_grok_grad_norm": None,
            "slingshot_count": None,
            "min_post_grok_val_acc": None,
        }

    post_rows = [r for r in history if int(r["step"]) > t_grok]
    if not post_rows:
        return {
            "max_post_grok_grad_norm": 0.0,
            "slingshot_count": 0,
            "min_post_grok_val_acc": float(history[-1]["val_acc"]),
        }

    post_grad_norms = [float(r["grad_norm"]) for r in post_rows]
    post_val_accs = [float(r["val_acc"]) for r in post_rows]
    slingshot_count = sum(
        1
        for r in post_rows
        if (float(r["val_acc"]) < grok_val_threshold) or (float(r["grad_norm"]) > grad_spike_threshold)
    )

    return {
        "max_post_grok_grad_norm": float(max(post_grad_norms)),
        "slingshot_count": int(slingshot_count),
        "min_post_grok_val_acc": float(min(post_val_accs)),
    }


def compute_gini(values: np.ndarray) -> float:
    """Compute Gini coefficient in [0, 1] for non-negative spectral power values."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = np.maximum(arr, 0.0)
    total = float(arr.sum())
    if arr.size == 0 or total <= 0.0:
        return 0.0
    arr_sorted = np.sort(arr)
    n = arr_sorted.size
    index = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(index * arr_sorted) / (n * total)) - (n + 1.0) / n)


def analyze_embedding_fourier(
    embedding_matrix: np.ndarray,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Compute 1D and 2D DFT power spectra and concentration metrics for W_E[:p].
    """
    w = np.asarray(embedding_matrix, dtype=np.float64)
    p = w.shape[0]
    w_centered = w - w.mean(axis=0, keepdims=True)

    fft_1d = np.fft.rfft(w_centered, axis=0)
    power_1d_full = np.sum(np.abs(fft_1d) ** 2, axis=1)
    power_1d_non_dc = power_1d_full[1:]
    freqs_1d = np.arange(1, len(power_1d_full), dtype=np.int64)

    total_1d = float(power_1d_non_dc.sum())
    if total_1d > 0.0:
        norm_power_1d = power_1d_non_dc / total_1d
        top_idx = np.argsort(power_1d_non_dc)[::-1][:top_k]
        top_k_ratio_1d = float(power_1d_non_dc[top_idx].sum() / total_1d)
        top_k_freqs_1d = [int(freqs_1d[i]) for i in top_idx]
        top_k_fracs_1d = [float(norm_power_1d[i]) for i in top_idx]
    else:
        norm_power_1d = np.zeros_like(power_1d_non_dc)
        top_k_ratio_1d = 0.0
        top_k_freqs_1d = []
        top_k_fracs_1d = []

    gini_1d = compute_gini(power_1d_non_dc)

    sim_matrix = w_centered @ w_centered.T
    fft_2d = np.fft.fft2(sim_matrix)
    power_2d = np.abs(fft_2d) ** 2
    power_2d_non_dc = power_2d.copy()
    power_2d_non_dc[0, 0] = 0.0

    total_2d = float(power_2d_non_dc.sum())
    if total_2d > 0.0:
        flat_2d = power_2d_non_dc.ravel()
        top_2d_idx = np.argsort(flat_2d)[::-1][:top_k]
        top_k_ratio_2d = float(flat_2d[top_2d_idx].sum() / total_2d)
    else:
        top_k_ratio_2d = 0.0

    gini_2d = compute_gini(power_2d_non_dc)

    return {
        "p": int(p),
        "freqs_1d": freqs_1d.tolist(),
        "power_1d_non_dc": power_1d_non_dc.tolist(),
        "norm_power_1d": norm_power_1d.tolist(),
        "top5_energy_ratio_1d": top_k_ratio_1d,
        "top5_freqs_1d": top_k_freqs_1d,
        "top5_fracs_1d": top_k_fracs_1d,
        "gini_1d": gini_1d,
        "power_2d_shifted": np.fft.fftshift(power_2d_non_dc).tolist(),
        "top5_energy_ratio_2d": top_k_ratio_2d,
        "gini_2d": gini_2d,
    }


def summarize_seed_history(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute scalar summary metrics (including slingshot stability) for one seed."""
    if not history:
        raise ValueError("Cannot summarize empty metrics history.")

    last = history[-1]
    weight_norms = [float(r["weight_l2_norm"]) for r in history]
    slingshot = compute_slingshot_metrics(history)

    return {
        "steps_to_99_train": steps_to_threshold(history, "train_acc", 0.99),
        "steps_to_95_val": steps_to_threshold(history, "val_acc", 0.95),
        "steps_to_95_test": steps_to_threshold(history, "test_acc", 0.95),
        "final_train_acc": float(last["train_acc"]),
        "final_val_acc": float(last["val_acc"]),
        "final_test_acc": float(last["test_acc"]),
        "final_train_loss": float(last["train_loss"]),
        "final_ce_loss": float(last.get("ce_loss", last["train_loss"])),
        "final_act_l2_loss": float(last.get("act_l2_loss", 0.0)),
        "final_val_loss": float(last["val_loss"]),
        "final_test_loss": float(last["test_loss"]),
        "peak_weight_norm": float(max(weight_norms)),
        "final_weight_norm": float(last["weight_l2_norm"]),
        "max_post_grok_grad_norm": slingshot["max_post_grok_grad_norm"],
        "slingshot_count": slingshot["slingshot_count"],
        "min_post_grok_val_acc": slingshot["min_post_grok_val_acc"],
        "total_steps": int(last["step"]),
        "elapsed_sec": float(last["elapsed_sec"]),
    }