from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import csv
import json
import logging
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from plot_step1 import generate_all_plots
from src.trainer import (
    TrainConfig,
    atomic_json_save,
    export_consolidated_metrics_csv,
    train_single_seed,
)


class FlushFileHandler(logging.FileHandler):
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


class FlushStreamHandler(logging.StreamHandler):
    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("grokking_runner")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    fh = FlushFileHandler(str(log_path), mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = FlushStreamHandler(sys.stdout)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def _agg_mean_std(values: List[Optional[float]]) -> Dict[str, Any]:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return {"mean": None, "std": None, "n_reached": 0, "n_total": len(values)}
    arr = np.asarray(valid, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=0)),
        "n_reached": len(valid),
        "n_total": len(values),
    }


def aggregate_summaries(
    per_seed_summaries: List[Dict[str, Any]],
    per_seed_forensics: List[Dict[str, Any]],
) -> Dict[str, Any]:
    scalar_keys = [
        "steps_to_99_train",
        "steps_to_95_val",
        "steps_to_95_test",
        "final_train_acc",
        "final_val_acc",
        "final_test_acc",
        "final_train_loss",
        "final_ce_loss",
        "final_act_l2_loss",
        "final_val_loss",
        "final_test_loss",
        "peak_weight_norm",
        "final_weight_norm",
        "max_post_grok_grad_norm",
        "slingshot_count",
        "min_post_grok_val_acc",
        "elapsed_sec",
    ]
    agg: Dict[str, Any] = {}
    for k in scalar_keys:
        agg[k] = _agg_mean_std([s.get(k) for s in per_seed_summaries])

    for stage in ("memorized", "final"):
        for metric_k in ("top5_energy_ratio_1d", "gini_1d", "top5_energy_ratio_2d", "gini_2d"):
            vals = [
                f[stage][metric_k]
                for f in per_seed_forensics
                if f.get(stage) is not None and metric_k in f[stage]
            ]
            agg[f"fourier_{stage}_{metric_k}"] = _agg_mean_std(vals)

    # Attach per-seed Fourier scalars into per_seed breakdown for unified CSV/JSON export
    forensics_by_seed = {int(f["seed"]): f for f in per_seed_forensics}
    enriched_per_seed: List[Dict[str, Any]] = []
    for s_entry in per_seed_summaries:
        entry = dict(s_entry)
        f_entry = forensics_by_seed.get(int(entry["seed"]), {})
        for stage in ("memorized", "final"):
            stage_dict = f_entry.get(stage) or {}
            for metric_k in ("top5_energy_ratio_1d", "gini_1d", "top5_energy_ratio_2d", "gini_2d"):
                entry[f"fourier_{stage}_{metric_k}"] = stage_dict.get(metric_k)
        enriched_per_seed.append(entry)

    return {
        "n_seeds": len(per_seed_summaries),
        "aggregate": agg,
        "per_seed": enriched_per_seed,
    }


def save_summary_csv(summary_data: Dict[str, Any], csv_path: Path) -> None:
    """Save tidy CSV containing aggregate (mean, std, n_reached, n_total) and per-seed columns."""
    agg = summary_data["aggregate"]
    per_seed = summary_data["per_seed"]
    seed_cols = [f"seed_{entry['seed']}" for entry in per_seed]

    tmp_path = csv_path.with_suffix(".csv.tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std", "n_reached", "n_total"] + seed_cols)
        for k, stats in agg.items():
            per_seed_vals = [entry.get(k) for entry in per_seed]
            writer.writerow(
                [k, stats["mean"], stats["std"], stats["n_reached"], stats["n_total"]] + per_seed_vals
            )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, csv_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Controlled Modular Addition Grokking Runner (Baseline & Variations 1-3)"
    )
    parser.add_argument("--output-dir", type=str, default="outputs/step1_baseline")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--checkpoint-every", type=int, default=2500)
    parser.add_argument("--p", type=int, default=97)
    parser.add_argument("--operation", type=str, default="add", choices=["add", "sub", "mul", "quad_sum", "cubic"])
    parser.add_argument("--train-frac", type=float, default=0.25)
    parser.add_argument("--n-layers", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--d-mlp", type=int, default=512)
    parser.add_argument("--activation", type=str, default="relu", choices=["relu", "gelu"])
    parser.add_argument("--no-layernorm", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=10)
    # Independent controlled interventions
    parser.add_argument("--dropout", type=float, default=0.0, help="Variation 2a: Transformer dropout rate")
    parser.add_argument(
        "--activation-l2-weight",
        type=float,
        default=0.0,
        help="Variation 2b: MLP post-ReLU activation L2 penalty weight",
    )
    parser.add_argument(
        "--use-sam",
        action="store_true",
        default=False,
        help="Variation 3: Enable Sharpness-Aware Minimization (SAM) wrapping AdamW",
    )
    parser.add_argument("--sam-rho", type=float, default=0.05, help="SAM perturbation radius rho")
    parser.add_argument(
        "--allow-combined",
        action="store_true",
        default=False,
        help="Explicitly allow combining multiple interventions simultaneously",
    )
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    active_interventions = []
    if args.dropout > 0.0:
        active_interventions.append(f"dropout={args.dropout}")
    if args.activation_l2_weight > 0.0:
        active_interventions.append(f"activation_l2_weight={args.activation_l2_weight}")
    if args.use_sam:
        active_interventions.append(f"sam_rho={args.sam_rho}")

    if len(active_interventions) > 1 and not args.allow_combined:
        raise ValueError(
            f"Interventions must be run independently (got: {', '.join(active_interventions)}). "
            "Pass --allow-combined only if you explicitly intend to stack interventions."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pid_path = output_dir / "run.pid"
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")

    logger = setup_logger(output_dir / "train_run.log")
    wall_start = time.perf_counter()

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            gpu_name = torch.cuda.get_device_name(0)
        else:
            gpu_name = "CPU"

        cfg = TrainConfig(
            p=args.p,
            operation=args.operation,
            train_frac=args.train_frac,
            n_layers=args.n_layers,
            d_model=args.d_model,
            n_heads=args.n_heads,
            d_mlp=args.d_mlp,
            activation=args.activation,
            use_layernorm=not args.no_layernorm,
            dropout=args.dropout,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
            steps=args.steps,
            log_every=args.log_every,
            checkpoint_every=args.checkpoint_every,
            activation_l2_weight=args.activation_l2_weight,
            use_sam=args.use_sam,
            sam_rho=args.sam_rho,
        )

        logger.info("=" * 72)
        logger.info(
            f"Starting Run | PID={os.getpid()} | Device={gpu_name} | "
            f"Interventions={active_interventions or ['baseline']} | Resume={args.resume}"
        )
        logger.info(f"Seeds={args.seeds} | OutputDir={output_dir.resolve()}")
        logger.info(f"Hyperparameters: {json.dumps(asdict(cfg))}")
        logger.info("=" * 72)

        per_seed_summaries: List[Dict[str, Any]] = []
        per_seed_forensics: List[Dict[str, Any]] = []
        audit_info: Dict[str, Any] = {}

        for seed in args.seeds:
            seed_summary, seed_forensics, audit_info = train_single_seed(
                seed=seed,
                cfg=cfg,
                output_dir=output_dir,
                device=device,
                logger=logger,
                resume=args.resume,
            )
            per_seed_summaries.append(seed_summary)
            per_seed_forensics.append(seed_forensics)

        # Consolidated single-file multi-seed exports
        all_metrics_path = export_consolidated_metrics_csv(output_dir, args.seeds)

        forensics_all_seeds = {str(f["seed"]): f for f in per_seed_forensics}
        atomic_json_save(forensics_all_seeds, output_dir / "forensics_all_seeds.json")

        summary_data = aggregate_summaries(per_seed_summaries, per_seed_forensics)
        atomic_json_save(summary_data, output_dir / "summary_all_seeds.json")
        save_summary_csv(summary_data, output_dir / "summary_all_seeds.csv")

        # Keep legacy summary_step1.* aliases for backward compatibility
        atomic_json_save(summary_data, output_dir / "summary_step1.json")
        save_summary_csv(summary_data, output_dir / "summary_step1.csv")

        plot_paths = generate_all_plots(
            output_dir=output_dir,
            seeds=args.seeds,
            p=cfg.p,
            summary_data=summary_data,
        )
        logger.info(f"Consolidated metrics -> {all_metrics_path.name} | Plots -> {plot_paths}")

        total_wall_sec = time.perf_counter() - wall_start
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 0.0
        )

        metadata = {
            "total_params": audit_info.get("total_params"),
            "trainable_params": audit_info.get("trainable_params"),
            "n_train": audit_info.get("n_train"),
            "n_val": audit_info.get("n_val"),
            "n_test": audit_info.get("n_test"),
            "p": cfg.p,
            "gpu_name": gpu_name,
            "peak_vram_mb": peak_vram_mb,
            "total_wall_clock_sec": total_wall_sec,
            "seeds": args.seeds,
            "interventions": active_interventions or ["baseline"],
            "hyperparameters": asdict(cfg),
            "plots": plot_paths,
        }
        atomic_json_save(metadata, output_dir / "run_metadata.json")

        agg = summary_data["aggregate"]
        logger.info(
            "Aggregated Results | "
            f"steps_to_95_val={agg['steps_to_95_val']['mean']} ± {agg['steps_to_95_val']['std']} | "
            f"steps_to_95_test={agg['steps_to_95_test']['mean']} ± {agg['steps_to_95_test']['std']} | "
            f"slingshot_count={agg['slingshot_count']['mean']} ± {agg['slingshot_count']['std']} | "
            f"final_test_acc={agg['final_test_acc']['mean']:.4f} ± {agg['final_test_acc']['std']:.4f} | "
            f"peak_vram={peak_vram_mb:.1f} MB | wall_time={total_wall_sec:.1f}s"
        )
    except Exception:
        logger.error("Unhandled exception during execution:\n" + traceback.format_exc())
        raise
    finally:
        if pid_path.exists():
            pid_path.unlink()


if __name__ == "__main__":
    main()