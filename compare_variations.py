from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from run_step1_baseline import aggregate_summaries, save_summary_csv
from src.metrics import summarize_seed_history
from src.trainer import atomic_json_save, export_consolidated_metrics_csv

DEFAULT_VARIATIONS = [
    ("var1b", "Var 1b: Baseline (WD=1.0, LN)", "outputs/var1b_tf025_ln", "#1f77b4"),
    ("var2a", "Var 2a: Dropout (p=0.1)", "outputs/var2a_dropout01", "#ff7f0e"),
    ("var2b", "Var 2b: MLP Act L2 (1e-3)", "outputs/var2b_act_l2", "#2ca02c"),
    ("var3", "Var 3: SAM (rho=0.05)", "outputs/var3_sam", "#9467bd"),
]

KEY_METRICS = [
    "steps_to_99_train",
    "steps_to_95_val",
    "steps_to_95_test",
    "final_val_acc",
    "final_test_acc",
    "peak_weight_norm",
    "final_weight_norm",
    "max_post_grok_grad_norm",
    "slingshot_count",
    "min_post_grok_val_acc",
    "fourier_memorized_gini_1d",
    "fourier_final_gini_1d",
    "fourier_memorized_top5_energy_ratio_1d",
    "fourier_final_top5_energy_ratio_1d",
    "fourier_memorized_gini_2d",
    "fourier_final_gini_2d",
    "elapsed_sec",
]


def ensure_consolidated_artifacts(var_dir: Path, seeds: List[int]) -> bool:
    """
    Ensure metrics_all_seeds.csv, forensics_all_seeds.json, summary_all_seeds.json,
    and summary_all_seeds.csv exist (backfilling cleanly for pre-existing runs like var1b).
    """
    if not var_dir.exists():
        return False

    available_seeds = [s for s in seeds if (var_dir / f"metrics_seed{s}.csv").exists()]
    if not available_seeds:
        return False

    metrics_all = var_dir / "metrics_all_seeds.csv"
    forensics_all = var_dir / "forensics_all_seeds.json"
    summary_all_json = var_dir / "summary_all_seeds.json"
    summary_all_csv = var_dir / "summary_all_seeds.csv"

    needs_backfill = not (
        metrics_all.exists()
        and forensics_all.exists()
        and summary_all_json.exists()
        and summary_all_csv.exists()
    )

    if summary_all_json.exists():
        with open(summary_all_json, "r", encoding="utf-8") as f:
            existing = json.load(f)
        if "slingshot_count" not in existing.get("aggregate", {}):
            needs_backfill = True

    if not needs_backfill:
        return True

    export_consolidated_metrics_csv(var_dir, available_seeds)

    per_seed_summaries: List[Dict[str, Any]] = []
    per_seed_forensics: List[Dict[str, Any]] = []

    for s in available_seeds:
        with open(var_dir / f"metrics_seed{s}.csv", "r", encoding="utf-8") as f:
            hist = [
                {k: (int(v) if k == "step" else float(v)) for k, v in row.items()}
                for row in csv.DictReader(f)
            ]
        s_sum = summarize_seed_history(hist)
        s_sum["seed"] = s
        per_seed_summaries.append(s_sum)

        f_path = var_dir / f"forensics_seed{s}.json"
        if f_path.exists():
            with open(f_path, "r", encoding="utf-8") as f:
                per_seed_forensics.append(json.load(f))
        else:
            per_seed_forensics.append(
                {"seed": s, "has_memorized_ckpt": False, "has_final_ckpt": False, "memorized": None, "final": None}
            )

    atomic_json_save({str(f["seed"]): f for f in per_seed_forensics}, forensics_all)
    summary_data = aggregate_summaries(per_seed_summaries, per_seed_forensics)
    atomic_json_save(summary_data, summary_all_json)
    save_summary_csv(summary_data, summary_all_csv)
    return True


def _load_grouped_metrics(metrics_csv: Path) -> Dict[int, Dict[str, np.ndarray]]:
    by_seed: Dict[int, Dict[str, List[float]]] = {}
    with open(metrics_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            s = int(float(row["seed"]))
            bucket = by_seed.setdefault(s, {})
            for k, v in row.items():
                if k == "seed":
                    continue
                bucket.setdefault(k, []).append(float(v))
    return {s: {k: np.asarray(v, dtype=np.float64) for k, v in d.items()} for s, d in by_seed.items()}


def _fmt_mean_std(entry: Dict[str, Any], precision: int = 3) -> str:
    m, sd = entry.get("mean"), entry.get("std")
    if m is None:
        return "N/A"
    if precision == 0:
        return f"{m:.0f} ± {sd:.0f}"
    return f"{m:.{precision}f} ± {sd:.{precision}f}"


def plot_cross_variation_curves(
    loaded_vars: List[Tuple[str, str, Path, str]],
    out_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    # 1. Test Accuracy + Weight L2 Norm trajectories
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)
    for _, label, vdir, color in loaded_vars:
        grouped = _load_grouped_metrics(vdir / "metrics_all_seeds.csv")
        logs = list(grouped.values())
        min_len = min(len(d["step"]) for d in logs)
        steps = np.where(logs[0]["step"][:min_len] <= 0, 1.0, logs[0]["step"][:min_len])

        acc_arr = np.stack([d["test_acc"][:min_len] for d in logs], axis=0)
        acc_m, acc_s = acc_arr.mean(axis=0), acc_arr.std(axis=0, ddof=0)
        ax1.plot(steps, acc_m, label=label, color=color, linewidth=2.0)
        ax1.fill_between(steps, np.clip(acc_m - acc_s, 0, 1), np.clip(acc_m + acc_s, 0, 1), color=color, alpha=0.14)

        wn_arr = np.stack([d["weight_l2_norm"][:min_len] for d in logs], axis=0)
        wn_m, wn_s = wn_arr.mean(axis=0), wn_arr.std(axis=0, ddof=0)
        ax2.plot(steps, wn_m, label=label, color=color, linewidth=2.0)
        ax2.fill_between(steps, wn_m - wn_s, wn_m + wn_s, color=color, alpha=0.14)

    ax1.axhline(0.95, color="#555555", linestyle=":", linewidth=1.2, label="95% Grokking Threshold")
    ax1.set_xscale("log")
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_xlabel("Optimization Steps (log scale)")
    ax1.set_ylabel("Test Accuracy")
    ax1.set_title("Test Generalization Across Controlled Interventions")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.9)

    ax2.set_xscale("log")
    ax2.set_xlabel("Optimization Steps (log scale)")
    ax2.set_ylabel("Total Parameter L2 Norm")
    ax2.set_title("Weight Norm Growth & Collapse Trajectories")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(out_dir / "comparison_grokking_and_wnorm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Post-grokking Slingshot Dynamics (Grad Norm & Val Acc)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=300)
    for _, label, vdir, color in loaded_vars:
        grouped = _load_grouped_metrics(vdir / "metrics_all_seeds.csv")
        logs = list(grouped.values())
        min_len = min(len(d["step"]) for d in logs)
        steps = logs[0]["step"][:min_len]

        gn_arr = np.stack([d["grad_norm"][:min_len] for d in logs], axis=0)
        gn_max = gn_arr.max(axis=0)
        ax1.plot(steps, np.maximum(gn_max, 1e-6), label=f"{label} (max across seeds)", color=color, linewidth=1.5, alpha=0.88)

        va_arr = np.stack([d["val_acc"][:min_len] for d in logs], axis=0)
        va_min = va_arr.min(axis=0)
        ax2.plot(steps, va_min, label=f"{label} (min across seeds)", color=color, linewidth=1.6, alpha=0.9)

    ax1.axhline(20.0, color="#d62728", linestyle="--", linewidth=1.2, label="Slingshot Grad Spike (20.0)")
    ax1.set_yscale("log")
    ax1.set_xlabel("Optimization Steps (linear scale)")
    ax1.set_ylabel("Gradient L2 Norm (log scale)")
    ax1.set_title("Gradient Spikes (Slingshot Signatures)")
    ax1.legend(loc="upper right", fontsize=8, frameon=True)

    ax2.axhline(0.95, color="#d62728", linestyle="--", linewidth=1.2, label="Val Acc Stability Floor (0.95)")
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xlabel("Optimization Steps (linear scale)")
    ax2.set_ylabel("Worst-Seed Validation Accuracy")
    ax2.set_title("Post-Grokking Validation Stability")
    ax2.legend(loc="lower right", fontsize=8, frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "comparison_slingshot_stability.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fourier_comparison(
    summaries: Dict[str, Dict[str, Any]],
    loaded_vars: List[Tuple[str, str, Path, str]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5), dpi=300)
    short_names = [k for k, _, _, _ in loaded_vars]
    x = np.arange(len(short_names))
    width = 0.36

    panels = [
        ("1D DFT Gini", "fourier_memorized_gini_1d", "fourier_final_gini_1d"),
        ("1D Top-5 Energy Ratio", "fourier_memorized_top5_energy_ratio_1d", "fourier_final_top5_energy_ratio_1d"),
        ("2D DFT Gini", "fourier_memorized_gini_2d", "fourier_final_gini_2d"),
    ]

    for ax, (title, mem_key, fin_key) in zip(axes, panels):
        mem_m = [summaries[k]["aggregate"][mem_key]["mean"] or 0.0 for k in short_names]
        mem_s = [summaries[k]["aggregate"][mem_key]["std"] or 0.0 for k in short_names]
        fin_m = [summaries[k]["aggregate"][fin_key]["mean"] or 0.0 for k in short_names]
        fin_s = [summaries[k]["aggregate"][fin_key]["std"] or 0.0 for k in short_names]

        ax.bar(x - width / 2, mem_m, width, yerr=mem_s, capsize=3, label="Memorized Ckpt", color="#d62728", alpha=0.82)
        ax.bar(x + width / 2, fin_m, width, yerr=fin_s, capsize=3, label="Final (Step 25k)", color="#2ca02c", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(short_names)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.spines["top"].set_visible(False)

    axes[0].set_ylabel("Spectral Concentration (Mean ± Std)")
    axes[0].legend(loc="upper left", frameon=True)
    fig.suptitle("Fourier Sparsity Shift: Memorized vs. Final Representations", y=1.02)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_fourier_sparsity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_comparison(out_dir: Path, seeds: List[int]) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    loaded_vars: List[Tuple[str, str, Path, str]] = []
    summaries: Dict[str, Dict[str, Any]] = {}

    for key, label, rel_path, color in DEFAULT_VARIATIONS:
        vdir = Path(rel_path)
        if ensure_consolidated_artifacts(vdir, seeds):
            with open(vdir / "summary_all_seeds.json", "r", encoding="utf-8") as f:
                summaries[key] = json.load(f)
            loaded_vars.append((key, label, vdir, color))
        else:
            print(f"[INFO] Skipping {key} ({rel_path}): results not found yet.")

    if not loaded_vars:
        raise FileNotFoundError("No variation output directories found to compare.")

    # Export clean comparison CSV & JSON
    csv_path = out_dir / "comparison_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["variation", "label"] + [f"{m}_mean" for m in KEY_METRICS] + [f"{m}_std" for m in KEY_METRICS]
        writer.writerow(header)
        for key, label, _, _ in loaded_vars:
            agg = summaries[key]["aggregate"]
            means = [agg.get(m, {}).get("mean") for m in KEY_METRICS]
            stds = [agg.get(m, {}).get("std") for m in KEY_METRICS]
            writer.writerow([key, label] + means + stds)

    formatted_table: Dict[str, Dict[str, str]] = {}
    for key, label, _, _ in loaded_vars:
        agg = summaries[key]["aggregate"]
        formatted_table[key] = {
            "label": label,
            "steps_to_99_train": _fmt_mean_std(agg["steps_to_99_train"], 0),
            "steps_to_95_val": _fmt_mean_std(agg["steps_to_95_val"], 0),
            "steps_to_95_test": _fmt_mean_std(agg["steps_to_95_test"], 0),
            "final_test_acc": _fmt_mean_std(agg["final_test_acc"], 4),
            "slingshot_count": _fmt_mean_std(agg["slingshot_count"], 2),
            "max_post_grok_grad_norm": _fmt_mean_std(agg["max_post_grok_grad_norm"], 2),
            "min_post_grok_val_acc": _fmt_mean_std(agg["min_post_grok_val_acc"], 4),
            "fourier_final_gini_1d": _fmt_mean_std(agg["fourier_final_gini_1d"], 3),
            "fourier_final_top5_1d": _fmt_mean_std(agg["fourier_final_top5_energy_ratio_1d"], 3),
            "fourier_final_gini_2d": _fmt_mean_std(agg["fourier_final_gini_2d"], 3),
            "elapsed_sec": _fmt_mean_std(agg["elapsed_sec"], 1),
        }

    report = {
        "variations_included": [k for k, _, _, _ in loaded_vars],
        "formatted_mean_std": formatted_table,
        "raw_aggregates": {k: summaries[k]["aggregate"] for k in summaries},
    }
    atomic_json_save(report, out_dir / "comparison_summary.json")

    plot_cross_variation_curves(loaded_vars, out_dir)
    plot_fourier_comparison(summaries, loaded_vars, out_dir)

    print("\n=== Cross-Variation Summary (Mean ± Std across seeds) ===")
    for k, row in formatted_table.items():
        print(
            f"{k:6s} | T_95_val={row['steps_to_95_val']:12s} | T_95_test={row['steps_to_95_test']:12s} | "
            f"FinalTest={row['final_test_acc']:15s} | Slingshots={row['slingshot_count']:10s} | "
            f"1D_Gini={row['fourier_final_gini_1d']:12s} | Time={row['elapsed_sec']}s"
        )
    print(f"\nSaved comparison artifacts to {out_dir.resolve()}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-variation comparison for var1b, var2a, var2b, var3.")
    parser.add_argument("--output-dir", type=str, default="outputs/variation_comparison")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args()
    run_comparison(Path(args.output_dir), args.seeds)


if __name__ == "__main__":
    main()