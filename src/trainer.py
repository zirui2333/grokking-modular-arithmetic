from __future__ import annotations

import csv
import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.data import ModularDataset, build_modular_dataset
from src.metrics import (
    analyze_embedding_fourier,
    compute_accuracy,
    compute_grad_norm,
    compute_weight_l2_norm,
    summarize_seed_history,
)
from src.model import ModularTransformer, TransformerConfig
from src.optim import SAM

CSV_COLUMNS = [
    "step",
    "train_loss",
    "ce_loss",
    "act_l2_loss",
    "train_acc",
    "val_loss",
    "val_acc",
    "test_loss",
    "test_acc",
    "weight_l2_norm",
    "grad_norm",
    "elapsed_sec",
]

ALL_SEEDS_CSV_COLUMNS = ["seed"] + CSV_COLUMNS


@dataclass
class TrainConfig:
    p: int = 97
    operation: str = "add"
    train_frac: float = 0.25
    n_layers: int = 1
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    activation: str = "relu"
    use_layernorm: bool = True
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.98
    warmup_steps: int = 10
    steps: int = 25000
    log_every: int = 50
    checkpoint_every: int = 2500
    # Mutually exclusive interventions
    activation_l2_weight: float = 0.0
    use_sam: bool = False
    sam_rho: float = 0.05


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def safe_torch_load(path: Path, map_location: Any) -> Any:
    """Version-safe torch.load compatible with PyTorch 1.13 through 2.6+."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def atomic_torch_save(obj: Any, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def atomic_json_save(obj: Any, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _rewrite_csv_from_history(csv_path: Path, history: List[Dict[str, Any]]) -> None:
    tmp_path = csv_path.with_suffix(".csv.tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row[k] for k in CSV_COLUMNS})
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, csv_path)


def _capture_rng_states() -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: Dict[str, Any]) -> None:
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch"])
    if torch.cuda.is_available() and "cuda" in states:
        torch.cuda.set_rng_state_all(states["cuda"])


def _compute_train_objective(
    model: ModularTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    activation_l2_weight: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute (total_loss, ce_loss, act_l2_penalty).
    act_l2_penalty = activation_l2_weight * mean(h ** 2) over post-ReLU MLP hidden activations h.
    """
    if activation_l2_weight > 0.0:
        logits, acts = model(x, return_activations=True)
        ce_loss = F.cross_entropy(logits, y)
        raw_act_l2 = sum(torch.mean(h ** 2) for h in acts["mlp"]) / max(len(acts["mlp"]), 1)
        act_l2_penalty = activation_l2_weight * raw_act_l2
        total_loss = ce_loss + act_l2_penalty
        return total_loss, ce_loss, act_l2_penalty

    logits = model(x)
    ce_loss = F.cross_entropy(logits, y)
    zero = torch.zeros((), device=x.device, dtype=ce_loss.dtype)
    return ce_loss, ce_loss, zero


@torch.no_grad()
def evaluate_all_splits(
    model: ModularTransformer,
    dataset: ModularDataset,
    activation_l2_weight: float = 0.0,
) -> Dict[str, float]:
    """Strictly evaluate in model.eval() mode (disabling dropout)."""
    was_training = model.training
    model.eval()

    if activation_l2_weight > 0.0:
        train_logits, train_acts = model(dataset.train_x, return_activations=True)
        ce_loss_t = F.cross_entropy(train_logits, dataset.train_y)
        raw_act_l2_t = sum(torch.mean(h ** 2) for h in train_acts["mlp"]) / max(len(train_acts["mlp"]), 1)
        act_l2_loss = float((activation_l2_weight * raw_act_l2_t).item())
        ce_loss = float(ce_loss_t.item())
        train_loss = ce_loss + act_l2_loss
    else:
        train_logits = model(dataset.train_x)
        ce_loss = float(F.cross_entropy(train_logits, dataset.train_y).item())
        act_l2_loss = 0.0
        train_loss = ce_loss

    val_logits = model(dataset.val_x)
    test_logits = model(dataset.test_x)

    metrics = {
        "train_loss": train_loss,
        "ce_loss": ce_loss,
        "act_l2_loss": act_l2_loss,
        "train_acc": compute_accuracy(train_logits, dataset.train_y),
        "val_loss": float(F.cross_entropy(val_logits, dataset.val_y).item()),
        "val_acc": compute_accuracy(val_logits, dataset.val_y),
        "test_loss": float(F.cross_entropy(test_logits, dataset.test_y).item()),
        "test_acc": compute_accuracy(test_logits, dataset.test_y),
        "weight_l2_norm": compute_weight_l2_norm(model),
    }

    if was_training:
        model.train()
    return metrics


@torch.no_grad()
def _predict_with_confidence(
    model: ModularTransformer,
    x: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits = model(x)
    probs = F.softmax(logits, dim=-1)
    conf, preds = probs.max(dim=-1)
    return preds.cpu().numpy(), conf.cpu().numpy()


def run_seed_forensics(
    seed: int,
    cfg: TrainConfig,
    model_cfg: TransformerConfig,
    dataset: ModularDataset,
    output_dir: Path,
    device: torch.device,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """
    Compute numerical 1D/2D DFT Fourier concentration metrics and test-set prediction
    forensics comparing ckpt_memorized_seed{s}.pt vs ckpt_final_seed{s}.pt.
    """
    mem_ckpt_path = output_dir / f"ckpt_memorized_seed{seed}.pt"
    final_ckpt_path = output_dir / f"ckpt_final_seed{seed}.pt"

    forensics: Dict[str, Any] = {
        "seed": seed,
        "has_memorized_ckpt": mem_ckpt_path.exists(),
        "has_final_ckpt": final_ckpt_path.exists(),
        "memorized": None,
        "final": None,
    }

    eval_model = ModularTransformer(model_cfg).to(device=device, dtype=torch.float32)
    eval_model.eval()

    mem_preds: Optional[np.ndarray] = None
    mem_confs: Optional[np.ndarray] = None
    if mem_ckpt_path.exists():
        mem_ckpt = safe_torch_load(mem_ckpt_path, map_location=device)
        eval_model.load_state_dict(mem_ckpt["model_state_dict"])
        eval_model.eval()
        w_mem = eval_model.get_number_embeddings(cfg.p).cpu().numpy()
        fourier_mem = analyze_embedding_fourier(w_mem, top_k=5)
        forensics["memorized"] = {
            "step": int(mem_ckpt["step"]),
            "top5_energy_ratio_1d": fourier_mem["top5_energy_ratio_1d"],
            "top5_freqs_1d": fourier_mem["top5_freqs_1d"],
            "top5_fracs_1d": fourier_mem["top5_fracs_1d"],
            "gini_1d": fourier_mem["gini_1d"],
            "top5_energy_ratio_2d": fourier_mem["top5_energy_ratio_2d"],
            "gini_2d": fourier_mem["gini_2d"],
        }
        mem_preds, mem_confs = _predict_with_confidence(eval_model, dataset.test_x)
    else:
        logger.warning(
            f"[Seed {seed}] Memorization checkpoint not found (train_acc>=0.99 & val_acc<0.50 never triggered)."
        )

    final_preds: Optional[np.ndarray] = None
    final_confs: Optional[np.ndarray] = None
    if final_ckpt_path.exists():
        final_ckpt = safe_torch_load(final_ckpt_path, map_location=device)
        eval_model.load_state_dict(final_ckpt["model_state_dict"])
        eval_model.eval()
        w_final = eval_model.get_number_embeddings(cfg.p).cpu().numpy()
        fourier_final = analyze_embedding_fourier(w_final, top_k=5)
        forensics["final"] = {
            "step": int(final_ckpt["step"]),
            "top5_energy_ratio_1d": fourier_final["top5_energy_ratio_1d"],
            "top5_freqs_1d": fourier_final["top5_freqs_1d"],
            "top5_fracs_1d": fourier_final["top5_fracs_1d"],
            "gini_1d": fourier_final["gini_1d"],
            "top5_energy_ratio_2d": fourier_final["top5_energy_ratio_2d"],
            "gini_2d": fourier_final["gini_2d"],
        }
        final_preds, final_confs = _predict_with_confidence(eval_model, dataset.test_x)

    forensics_path = output_dir / f"forensics_seed{seed}.json"
    atomic_json_save(forensics, forensics_path)

    test_x_cpu = dataset.test_x.cpu().numpy()
    test_y_cpu = dataset.test_y.cpu().numpy()
    preds_csv_path = output_dir / f"sample_preds_seed{seed}.csv"
    with open(preds_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "a",
                "b",
                "target",
                "pred_at_memorized",
                "conf_at_memorized",
                "pred_at_final",
                "conf_at_final",
            ]
        )
        for i in range(len(test_y_cpu)):
            a_val = int(test_x_cpu[i, 0])
            b_val = int(test_x_cpu[i, 2])
            t_val = int(test_y_cpu[i])
            p_mem = int(mem_preds[i]) if mem_preds is not None else -1
            c_mem = f"{float(mem_confs[i]):.6f}" if mem_confs is not None else ""
            p_fin = int(final_preds[i]) if final_preds is not None else -1
            c_fin = f"{float(final_confs[i]):.6f}" if final_confs is not None else ""
            writer.writerow([a_val, b_val, t_val, p_mem, c_mem, p_fin, c_fin])
        f.flush()
        os.fsync(f.fileno())

    logger.info(
        f"[Seed {seed}] Saved forensics -> {forensics_path.name} and {preds_csv_path.name}"
    )
    return forensics


def export_consolidated_metrics_csv(output_dir: Path, seeds: List[int]) -> Path:
    """
    Concatenate per-seed CSV logs into a single tidy pandas-ready CSV:
    seed,step,train_loss,ce_loss,act_l2_loss,train_acc,val_loss,val_acc,test_loss,test_acc,weight_l2_norm,grad_norm,elapsed_sec
    """
    out_path = output_dir / "metrics_all_seeds.csv"
    tmp_path = out_path.with_suffix(".csv.tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as out_f:
        writer = csv.DictWriter(out_f, fieldnames=ALL_SEEDS_CSV_COLUMNS)
        writer.writeheader()
        for s in seeds:
            seed_csv = output_dir / f"metrics_seed{s}.csv"
            if not seed_csv.exists():
                continue
            with open(seed_csv, "r", encoding="utf-8") as in_f:
                reader = csv.DictReader(in_f)
                for row in reader:
                    normalized = {
                        "seed": s,
                        "step": row["step"],
                        "train_loss": row["train_loss"],
                        "ce_loss": row.get("ce_loss", row["train_loss"]),
                        "act_l2_loss": row.get("act_l2_loss", "0.0"),
                        "train_acc": row["train_acc"],
                        "val_loss": row["val_loss"],
                        "val_acc": row["val_acc"],
                        "test_loss": row["test_loss"],
                        "test_acc": row["test_acc"],
                        "weight_l2_norm": row["weight_l2_norm"],
                        "grad_norm": row["grad_norm"],
                        "elapsed_sec": row["elapsed_sec"],
                    }
                    writer.writerow(normalized)
        out_f.flush()
        os.fsync(out_f.fileno())
    os.replace(tmp_path, out_path)
    return out_path


def train_single_seed(
    seed: int,
    cfg: TrainConfig,
    output_dir: Path,
    device: torch.device,
    logger: logging.Logger,
    resume: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Train one seed with full-batch float32 AdamW (or SAM-wrapped AdamW),
    unbuffered CSV logging, atomic periodic recovery checkpoints, and forensics.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    done_sentinel = output_dir / f"seed_{seed}.done"
    summary_path = output_dir / f"summary_seed{seed}.json"
    forensics_path = output_dir / f"forensics_seed{seed}.json"
    latest_ckpt_path = output_dir / f"ckpt_latest_seed{seed}.pt"
    mem_ckpt_path = output_dir / f"ckpt_memorized_seed{seed}.pt"
    final_ckpt_path = output_dir / f"ckpt_final_seed{seed}.pt"
    csv_path = output_dir / f"metrics_seed{seed}.csv"

    set_seed(seed)
    dataset = build_modular_dataset(
        p=cfg.p,
        operation=cfg.operation,
        train_frac=cfg.train_frac,
        seed=seed,
    ).to(device)

    model_cfg = TransformerConfig(
        vocab_size=dataset.vocab_size,
        num_classes=cfg.p,
        max_seq_len=4,
        n_layers=cfg.n_layers,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_mlp=cfg.d_mlp,
        activation=cfg.activation,
        use_layernorm=cfg.use_layernorm,
        dropout=cfg.dropout,
    )
    model = ModularTransformer(model_cfg).to(device=device, dtype=torch.float32)
    total_params, trainable_params = model.count_parameters()

    audit_info = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "n_train": dataset.n_train,
        "n_val": dataset.n_val,
        "n_test": dataset.n_test,
        "p": dataset.p,
    }

    # Seed-level skip if already completed
    if resume and done_sentinel.exists() and summary_path.exists():
        logger.info(f"[Seed {seed}] Found {done_sentinel.name}; skipping completed seed.")
        with open(summary_path, "r", encoding="utf-8") as f:
            seed_summary = json.load(f)
        # Backfill slingshot metrics if resuming an older completed seed
        if "slingshot_count" not in seed_summary and csv_path.exists():
            with open(csv_path, "r", encoding="utf-8") as f:
                hist = [
                    {k: (int(v) if k == "step" else float(v)) for k, v in row.items()}
                    for row in csv.DictReader(f)
                ]
            seed_summary = summarize_seed_history(hist)
            seed_summary["seed"] = seed
            atomic_json_save(seed_summary, summary_path)

        if forensics_path.exists():
            with open(forensics_path, "r", encoding="utf-8") as f:
                seed_forensics = json.load(f)
        else:
            seed_forensics = run_seed_forensics(
                seed=seed,
                cfg=cfg,
                model_cfg=model_cfg,
                dataset=dataset,
                output_dir=output_dir,
                device=device,
                logger=logger,
            )
        return seed_summary, seed_forensics, audit_info

    opt_label = f"SAM(rho={cfg.sam_rho})+AdamW" if cfg.use_sam else "AdamW"
    logger.info(
        f"[Seed {seed}] Initialized ModularTransformer | "
        f"total_params={total_params:,} trainable_params={trainable_params:,} | "
        f"split=(train={dataset.n_train}, val={dataset.n_val}, test={dataset.n_test}) | "
        f"opt={opt_label} dropout={cfg.dropout} act_l2={cfg.activation_l2_weight} | "
        f"device={device} dtype=float32"
    )

    if cfg.use_sam:
        optimizer: Any = SAM(
            model.parameters(),
            base_optimizer_cls=torch.optim.AdamW,
            rho=cfg.sam_rho,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2),
        )
        scheduler_opt = optimizer.base_optimizer
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            betas=(cfg.beta1, cfg.beta2),
        )
        scheduler_opt = optimizer

    def lr_lambda(current_step: int) -> float:
        if cfg.warmup_steps <= 0:
            return 1.0
        return min(1.0, float(current_step + 1) / float(cfg.warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(scheduler_opt, lr_lambda=lr_lambda)

    start_step = 0
    history: List[Dict[str, Any]] = []
    memorized_saved = False
    elapsed_offset_sec = 0.0

    # Intra-seed checkpoint recovery
    if resume and latest_ckpt_path.exists():
        logger.info(f"[Seed {seed}] Resuming from {latest_ckpt_path.name} ...")
        ckpt = safe_torch_load(latest_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt["step"])
        history = list(ckpt["metrics_history"])
        for r in history:
            r.setdefault("ce_loss", r["train_loss"])
            r.setdefault("act_l2_loss", 0.0)
        memorized_saved = bool(ckpt.get("memorized_saved", mem_ckpt_path.exists()))
        elapsed_offset_sec = float(ckpt.get("elapsed_offset_sec", 0.0))
        if "rng_states" in ckpt:
            _restore_rng_states(ckpt["rng_states"])
        _rewrite_csv_from_history(csv_path, history)
        logger.info(f"[Seed {seed}] Resumed cleanly at step {start_step}/{cfg.steps}.")
    else:
        if csv_path.exists():
            csv_path.unlink()

    t_start = time.perf_counter()
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0

    with open(csv_path, "a", newline="", encoding="utf-8", buffering=1) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            csv_file.flush()
            os.fsync(csv_file.fileno())

        def log_row(step_idx: int, grad_norm_val: float) -> Dict[str, Any]:
            nonlocal memorized_saved
            eval_metrics = evaluate_all_splits(
                model, dataset, activation_l2_weight=cfg.activation_l2_weight
            )
            elapsed = elapsed_offset_sec + (time.perf_counter() - t_start)
            row: Dict[str, Any] = {
                "step": step_idx,
                "train_loss": eval_metrics["train_loss"],
                "ce_loss": eval_metrics["ce_loss"],
                "act_l2_loss": eval_metrics["act_l2_loss"],
                "train_acc": eval_metrics["train_acc"],
                "val_loss": eval_metrics["val_loss"],
                "val_acc": eval_metrics["val_acc"],
                "test_loss": eval_metrics["test_loss"],
                "test_acc": eval_metrics["test_acc"],
                "weight_l2_norm": eval_metrics["weight_l2_norm"],
                "grad_norm": grad_norm_val,
                "elapsed_sec": elapsed,
            }
            history.append(row)
            writer.writerow(row)
            csv_file.flush()
            os.fsync(csv_file.fileno())

            if (not memorized_saved) and row["train_acc"] >= 0.99 and row["val_acc"] < 0.50:
                atomic_torch_save(
                    {
                        "step": step_idx,
                        "seed": seed,
                        "model_state_dict": model.state_dict(),
                        "model_config": asdict(model_cfg),
                        "train_config": asdict(cfg),
                        "metrics": row,
                    },
                    mem_ckpt_path,
                )
                memorized_saved = True
                logger.info(
                    f"[Seed {seed}] Captured memorization checkpoint at step {step_idx} "
                    f"(train_acc={row['train_acc']:.4f}, val_acc={row['val_acc']:.4f})."
                )
            return row

        if start_step == 0 and len(history) == 0:
            row0 = log_row(0, 0.0)
            logger.info(
                f"[Seed {seed}] Step {0:5d}/{cfg.steps} | "
                f"train_acc={row0['train_acc']:.4f} val_acc={row0['val_acc']:.4f} "
                f"test_acc={row0['test_acc']:.4f} | w_norm={row0['weight_l2_norm']:.2f}"
            )

        model.train()
        for step in range(start_step + 1, cfg.steps + 1):
            model.train()
            if cfg.use_sam:
                # SAM Step 1 (Ascent): compute unperturbed gradient & grad_norm, then perturb w -> w + e_w
                optimizer.zero_grad(set_to_none=True)
                loss_1, _, _ = _compute_train_objective(
                    model, dataset.train_x, dataset.train_y, cfg.activation_l2_weight
                )
                loss_1.backward()
                grad_norm_val = optimizer.first_step(zero_grad=True)

                # SAM Step 2 (Descent): gradient at w + e_w, restore w, apply AdamW step once
                loss_2, _, _ = _compute_train_objective(
                    model, dataset.train_x, dataset.train_y, cfg.activation_l2_weight
                )
                loss_2.backward()
                optimizer.second_step(zero_grad=False)
                scheduler.step()
            else:
                optimizer.zero_grad(set_to_none=True)
                loss, _, _ = _compute_train_objective(
                    model, dataset.train_x, dataset.train_y, cfg.activation_l2_weight
                )
                loss.backward()
                grad_norm_val = compute_grad_norm(model)
                optimizer.step()
                scheduler.step()

            if step % cfg.log_every == 0 or step == cfg.steps:
                row = log_row(step, grad_norm_val)
                if step % max(cfg.log_every * 10, 500) == 0 or step == cfg.steps:
                    logger.info(
                        f"[Seed {seed}] Step {step:5d}/{cfg.steps} | "
                        f"ce/l2/va/te={row['ce_loss']:.4f}/{row['act_l2_loss']:.4f}/{row['val_loss']:.4f}/{row['test_loss']:.4f} | "
                        f"acc(tr/va/te)={row['train_acc']:.4f}/{row['val_acc']:.4f}/{row['test_acc']:.4f} | "
                        f"w_norm={row['weight_l2_norm']:.2f} | g_norm={row['grad_norm']:.3f} | "
                        f"t={row['elapsed_sec']:.1f}s"
                    )

            if cfg.checkpoint_every > 0 and step % cfg.checkpoint_every == 0 and step < cfg.steps:
                elapsed_now = elapsed_offset_sec + (time.perf_counter() - t_start)
                atomic_torch_save(
                    {
                        "step": step,
                        "seed": seed,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "metrics_history": history,
                        "memorized_saved": memorized_saved,
                        "elapsed_offset_sec": elapsed_now,
                        "rng_states": _capture_rng_states(),
                    },
                    latest_ckpt_path,
                )
                logger.info(f"[Seed {seed}] Saved atomic recovery checkpoint at step {step}.")

    atomic_torch_save(
        {
            "step": cfg.steps,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "model_config": asdict(model_cfg),
            "train_config": asdict(cfg),
            "metrics": history[-1],
        },
        final_ckpt_path,
    )

    seed_summary = summarize_seed_history(history)
    seed_summary["seed"] = seed
    atomic_json_save(seed_summary, summary_path)

    seed_forensics = run_seed_forensics(
        seed=seed,
        cfg=cfg,
        model_cfg=model_cfg,
        dataset=dataset,
        output_dir=output_dir,
        device=device,
        logger=logger,
    )

    done_sentinel.touch()
    if latest_ckpt_path.exists():
        latest_ckpt_path.unlink()

    logger.info(
        f"[Seed {seed}] Complete | steps_to_99_train={seed_summary['steps_to_99_train']} | "
        f"steps_to_95_val={seed_summary['steps_to_95_val']} | "
        f"steps_to_95_test={seed_summary['steps_to_95_test']} | "
        f"slingshots={seed_summary['slingshot_count']} | "
        f"final_test_acc={seed_summary['final_test_acc']:.4f}"
    )
    return seed_summary, seed_forensics, audit_info