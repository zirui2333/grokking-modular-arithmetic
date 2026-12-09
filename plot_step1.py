from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.metrics import analyze_embedding_fourier
from src.trainer import safe_torch_load


def _load_seed_csv(csv_path: Path) -> Dict[str, np.ndarray]:
    cols: Dict[str, List[float]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                cols.setdefault(k, []).append(float(v))
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_grokking_curves(
    output_dir: Path,
    seeds: List[int],
    summary_data: Optional[Dict[str, Any]] = None,
) -> Path:
    _configure_style()
    seed_logs = []
    for s in seeds:
        p = output_dir / f"metrics_seed{s}.csv"
        if p.exists():
            seed_logs.append(_load_seed_csv(p))
    if not seed_logs:
        raise FileNotFoundError(f"No metrics_seed*.csv files found in {output_dir}")

    min_len = min(len(d["step"]) for d in seed_logs)
    steps = seed_logs[0]["step"][:min_len].copy()
    plot_steps = np.where(steps <= 0, 1.0, steps)

    def stack_metric(key: str) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.stack([d[key][:min_len] for d in seed_logs], axis=0)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=0) if arr.shape[0] > 1 else np.zeros_like(mean)
        return mean, std

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=300)

    acc_specs = [
        ("train_acc", "Train Acc", "#1f77b4"),
        ("val_acc", "Val Acc", "#ff7f0e"),
        ("test_acc", "Test Acc", "#2ca02c"),
    ]
    for key, label, color in acc_specs:
        mean, std = stack_metric(key)
        ax1.plot(plot_steps, mean, label=label, color=color, linewidth=2.0)
        ax1.fill_between(
            plot_steps, np.clip(mean - std, 0.0, 1.0), np.clip(mean + std, 0.0, 1.0), color=color, alpha=0.18
        )

    t95_vals = []
    if summary_data and "per_seed" in summary_data:
        for entry in summary_data["per_seed"]:
            if entry.get("steps_to_95_test") is not None:
                t95_vals.append(float(entry["steps_to_95_test"]))
    else:
        for d in seed_logs:
            idx = np.where(d["test_acc"] >= 0.95)[0]
            if idx.size > 0:
                t95_vals.append(float(d["step"][idx[0]]))

    if t95_vals:
        mean_t95 = float(np.mean(t95_vals))
        ax1.axvline(
            mean_t95,
            color="#d62728",
            linestyle="--",
            linewidth=1.4,
            label=f"Mean 95% Test ({mean_t95:.0f} steps)",
        )

    ax1.set_xscale("log")
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_xlabel("Optimization Steps (log scale)")
    ax1.set_ylabel("Accuracy")
    ax1.set_title(f"{output_dir.name}: Phase Transition (Mean ± 1 Std, n={len(seed_logs)})")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    ce_key = "ce_loss" if "ce_loss" in seed_logs[0] else "train_loss"
    loss_specs = [
        (ce_key, "Train CE Loss", "#1f77b4"),
        ("val_loss", "Val CE Loss", "#ff7f0e"),
        ("test_loss", "Test CE Loss", "#2ca02c"),
    ]
    lines = []
    for key, label, color in loss_specs:
        mean, std = stack_metric(key)
        mean_pos = np.maximum(mean, 1e-7)
        low_pos = np.maximum(mean - std, 1e-7)
        high_pos = np.maximum(mean + std, 1e-7)
        (ln,) = ax2.plot(plot_steps, mean_pos, label=label, color=color, linewidth=1.8)
        ax2.fill_between(plot_steps, low_pos, high_pos, color=color, alpha=0.14)
        lines.append(ln)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Optimization Steps (log scale)")
    ax2.set_ylabel("Cross-Entropy Loss (log scale)")
    ax2.set_title("Cross-Entropy Dynamics & Weight Norm Collapse")

    ax2_twin = ax2.twinx()
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.grid(False)
    wn_mean, wn_std = stack_metric("weight_l2_norm")
    (ln_wn,) = ax2_twin.plot(
        plot_steps, wn_mean, label="Weight L2 Norm", color="#9467bd", linestyle="-.", linewidth=2.0
    )
    ax2_twin.fill_between(plot_steps, wn_mean - wn_std, wn_mean + wn_std, color="#9467bd", alpha=0.15)
    ax2_twin.set_ylabel("Total Parameter L2 Norm", color="#9467bd")
    ax2_twin.tick_params(axis="y", labelcolor="#9467bd")
    lines.append(ln_wn)

    labels = [l.get_label() for l in lines]
    ax2.legend(lines, labels, loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    save_path = output_dir / "step1_grokking_curves.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _extract_embedding_from_ckpt(ckpt_path: Path, p: int = 97) -> Tuple[np.ndarray, int]:
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    w = ckpt["model_state_dict"]["tok_emb.weight"][:p].detach().cpu().numpy()
    return w, int(ckpt["step"])


def plot_fourier_spectrum(
    output_dir: Path,
    seed: int,
    p: int = 97,
) -> Optional[Path]:
    _configure_style()
    mem_path = output_dir / f"ckpt_memorized_seed{seed}.pt"
    final_path = output_dir / f"ckpt_final_seed{seed}.pt"
    if not final_path.exists():
        return None

    w_final, step_final = _extract_embedding_from_ckpt(final_path, p=p)
    f_final = analyze_embedding_fourier(w_final, top_k=5)

    has_mem = mem_path.exists()
    if has_mem:
        w_mem, step_mem = _extract_embedding_from_ckpt(mem_path, p=p)
        f_mem = analyze_embedding_fourier(w_mem, top_k=5)
    else:
        step_mem = -1
        f_mem = None

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), dpi=300)

    ax = axes[0, 0]
    if has_mem and f_mem is not None:
        ax.bar(f_mem["freqs_1d"], f_mem["norm_power_1d"], color="#d62728", alpha=0.85, width=0.8)
        ax.set_title(
            f"1D DFT at Memorization (Seed {seed}, Step {step_mem})\n"
            f"Top-5 Energy={f_mem['top5_energy_ratio_1d']:.3f} | Gini={f_mem['gini_1d']:.3f}"
        )
    else:
        ax.text(0.5, 0.5, "Memorization checkpoint\nnot triggered in run", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"1D DFT at Memorization (Seed {seed})")
    ax.set_xlabel("Frequency k")
    ax.set_ylabel("Normalized Power")

    ax = axes[0, 1]
    ax.bar(f_final["freqs_1d"], f_final["norm_power_1d"], color="#2ca02c", alpha=0.85, width=0.8)
    ax.set_title(
        f"1D DFT at Final (Seed {seed}, Step {step_final})\n"
        f"Top-5 Energy={f_final['top5_energy_ratio_1d']:.3f} | Gini={f_final['gini_1d']:.3f}"
    )
    ax.set_xlabel("Frequency k")
    ax.set_ylabel("Normalized Power")

    ax = axes[1, 0]
    if has_mem and f_mem is not None:
        p2d_mem = np.log1p(np.asarray(f_mem["power_2d_shifted"], dtype=np.float64))
        im0 = ax.imshow(p2d_mem, cmap="inferno", aspect="auto")
        fig.colorbar(im0, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(
            f"2D DFT of $W_E W_E^T$ at Memorization (log1p)\n"
            f"Top-5 Energy={f_mem['top5_energy_ratio_2d']:.3f} | Gini={f_mem['gini_2d']:.3f}"
        )
    else:
        ax.text(0.5, 0.5, "Memorization checkpoint\nnot triggered in run", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("2D DFT at Memorization")
    ax.set_xlabel("Shifted Frequency $k_2$")
    ax.set_ylabel("Shifted Frequency $k_1$")

    ax = axes[1, 1]
    p2d_fin = np.log1p(np.asarray(f_final["power_2d_shifted"], dtype=np.float64))
    im1 = ax.imshow(p2d_fin, cmap="inferno", aspect="auto")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(
        f"2D DFT of $W_E W_E^T$ at Final (log1p)\n"
        f"Top-5 Energy={f_final['top5_energy_ratio_2d']:.3f} | Gini={f_final['gini_2d']:.3f}"
    )
    ax.set_xlabel("Shifted Frequency $k_2$")
    ax.set_ylabel("Shifted Frequency $k_1$")

    fig.tight_layout()
    save_path = output_dir / "step1_fourier_spectrum.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def generate_all_plots(
    output_dir: Path,
    seeds: List[int],
    p: int = 97,
    summary_data: Optional[Dict[str, Any]] = None,
) -> Dict[str, Optional[str]]:
    curves_path = plot_grokking_curves(output_dir=output_dir, seeds=seeds, summary_data=summary_data)
    fourier_path = plot_fourier_spectrum(output_dir=output_dir, seed=seeds[0], p=p)
    return {
        "grokking_curves": str(curves_path),
        "fourier_spectrum": str(fourier_path) if fourier_path is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate per-variation grokking and DFT plots.")
    parser.add_argument("--output-dir", type=str, default="outputs/step1_baseline")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--p", type=int, default=97)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    summary_data = None
    for candidate in ("summary_all_seeds.json", "summary_step1.json"):
        summary_path = out_dir / candidate
        if summary_path.exists():
            with open(summary_path, "r", encoding="utf-8") as f:
                summary_data = json.load(f)
            break

    paths = generate_all_plots(output_dir=out_dir, seeds=args.seeds, p=args.p, summary_data=summary_data)
    print(f"Saved plots: {paths}")


if __name__ == "__main__":
    main()