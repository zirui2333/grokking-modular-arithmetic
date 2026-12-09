````markdown
# Mechanistic & Optimization Dynamics of Grokking in Modular Arithmetic

A reproducible PyTorch research codebase investigating delayed generalization (**grokking**), post-transition **slingshot instabilities**, and **Fourier circuit formation** in single-layer decoder-only Transformers trained on modular addition $(a + b) \bmod 97$.

---

## Overview & Experimental Progression

When small Transformers are trained on algorithmic tasks with decoupled weight decay, they first memorize the training split (`train_acc >= 0.99`) while generalizing near chance, before undergoing an abrupt phase transition to near-perfect out-of-sample generalization thousands of steps later. This repository systematically isolates the architectural, regularization, and optimization geometry mechanisms governing this transition across **two experimental stages** and **three random seeds (`42, 123, 456`)**:

1. **Stage 1 — Normalization & Data Scarcity (`Baseline`, `Var 1a`, `Var 1b`):**

   - **Baseline (`train_frac = 0.30`, `LayerNorm = False`, `WD = 1.0`):** Fails to grok within `25,000` steps (`0 / 3` seeds reach `95%` test accuracy), stalling in an unnormalized, high-norm memorization regime.
   - **Variation 1a (`train_frac = 0.30`, `LayerNorm = True`, `WD = 1.0`):** Adding Pre-Norm `LayerNorm` unlocks rapid, deterministic grokking across all seeds ($T_{\text{grok}} = 2,416.7 \pm 413.0$ steps) via radial scale invariance and effective weight decay pressure.
   - **Variation 1b (`train_frac = 0.25`, `LayerNorm = True`, `WD = 1.0`):** Reducing the training split from `30%` to `25%` (`2,352` training pairs) widens the memorization plateau ($T_{\text{grok}} = 6,866.7 \pm 1,366.5$ steps) and induces pronounced post-grokking **slingshot gradient spikes** (`max_post_grok_grad_norm` $= 51.26 \pm 8.88$), establishing a sensitive controlled anchor for Stage 2.

2. **Stage 2 — Controlled Interventions on Variation 1b (`Var 2a`, `Var 2b`, `Var 3`):**
   Holding parameter count (`223,616`), dataset splits, seeds (`42, 123, 456`), and base `AdamW` hyperparameters (`lr = 1e-3`, `weight_decay = 1.0`) strictly invariant to Variation 1b, we evaluate three mutually exclusive interventions:
   - **Variation 2a — Stochastic Dropout (`dropout = 0.1`):** Applies Bernoulli dropout ($p = 0.1$) to post-softmax attention weights and residual projections during training, compressing grokking delay by **11.6×** (`583.3` vs. `6,766.7` steps) and reducing post-grokking slingshot count to `0.00 ± 0.00`.
   - **Variation 2b — MLP Activation L2 Regularization (`activation_l2_weight = 1e-3`):** Augments cross-entropy with $\lambda_{\text{act}} \cdot \mathbb{E}[h^2]$ on post-ReLU MLP activations $h$, achieving the lowest steady-state test cross-entropy (`3.90e-4`) and a modest speedup ($T_{\text{grok}} = 6,183.3$ steps) while leaving slingshot spikes active.
   - **Variation 3 — Sharpness-Aware Minimization (`use_sam = True`, `sam_rho = 0.05`):** Wraps `AdamW` in `SAM` ($\rho = 0.05$) to penalize sharp memorization basins, cutting $T_{\text{grok}}$ more than in half (`3,233.3` steps), suppressing maximum post-grokking gradient spikes by **90×** (`0.57` vs. `51.26`), and achieving the highest 1D/2D Fourier spectral concentration (`gini_1d = 0.7369`, `gini_2d = 0.9909`).

---

## Repository Structure

```text
.
├── run_step1_baseline.py        # Main CLI entrypoint for training, checkpointing, forensics & plots
├── run_var2_var3_suite.py       # Sequential HPC runner for Variations 2a, 2b, and 3 (--resume & PID)
├── compare_variations.py        # Cross-variation aggregator and comparison figure generator
├── src/
│   ├── data.py                  # Modular addition dataset ([a, op, b, =] -> (a + b) mod 97) & splits
│   ├── model.py                 # Single-layer Transformer (Pre-Norm / No-Norm) with MLP activation hooks
│   ├── optim.py                 # Sharpness-Aware Minimization (SAM) wrapper around AdamW
│   ├── metrics.py               # Grokking milestones, Slingshot stability detectors, & 1D/2D DFT metrics
│   ├── trainer.py               # Full-batch training loop, atomic logging & memorization checkpointing
│   └── plot_step1.py            # Phase transition curves & 1D/2D Fourier spectrum visualizations
└── outputs/                     # Generated logs, checkpoints, JSON summaries, and high-DPI plots
```
````

---

## Model Architecture & Diagnostic Telemetry

### Model & Optimization Baseline (`Variation 1b` Anchor)

- **Task & Vocabulary (`src/data.py`):** All $97 \times 97 = 9,409$ ordered pairs $(a, b) \in \mathbb{Z}_{97}^2$ formatted as 4-token sequences `[a, op, b, =]` (`vocab_size = 99`) predicting $(a + b) \bmod 97$. At `train_frac = 0.25`, each seed partitions the dataset into `2,352` train, `3,528` validation, and `3,529` test examples.
- **Transformer Architecture (`src/model.py`):** 1-layer causal decoder-only Transformer with $d_{\text{model}} = 128$, `n_heads = 4` (`head_dim = 32`), $d_{\text{mlp}} = 512$ (`ReLU`), learned token/positional embeddings, and final `LayerNorm` before a bias-free unembedding projection $W_U \in \mathbb{R}^{128 \times 97}$ (`223,616` trainable parameters).
- **Optimization (`src/trainer.py`, `src/optim.py`):** Full-batch `AdamW` (`lr = 1e-3`, `weight_decay = 1.0`, $\beta_1 = 0.9$, $\beta_2 = 0.98$, `10`-step linear warmup) for `25,000` optimizer steps in `float32`.

### Mechanistic & Stability Metrics (`src/metrics.py`)

- **Grokking Milestones:** `steps_to_99_train` ($T_{\text{mem}}$), `steps_to_95_val`, and `steps_to_95_test` ($T_{\text{grok}}$), evaluated every `50` steps (`501` checkpoints per run).
- **Post-Grokking Slingshot Diagnostics:** Evaluated strictly for steps $t > T_{\text{grok}}$ (after first reaching `val_acc >= 0.95`), tracking `max_post_grok_grad_norm`, `min_post_grok_val_acc`, and `slingshot_count` (evaluation steps where `val_acc < 0.95` or `grad_norm > 20.0`).
- **1D & 2D Fourier Spectral Forensics:** Automatically snapshots the pure memorization state (`ckpt_memorized_seed{s}.pt`, first step with `train_acc >= 0.99` and `val_acc < 0.50`) and the final state (`Step 25,000`). Computes the non-DC 1D DFT power spectrum of mean-centered token embeddings $W_E[:97]$ and the 2D DFT spectrum of the embedding Gram matrix $W_E W_E^T$, summarized via Gini coefficients (`gini_1d`, `gini_2d`) and `top5_energy_ratio_1d`.

---

## Quickstart & Reproduction

### 1. Environment Setup

```bash
pip install torch numpy matplotlib

```

All runs were executed on a single `NVIDIA A100-SXM4-40GB` GPU (`133.9–171.9 MB` peak VRAM; ~`2.4–3.5 min` per seed).

### 2. Run Stage 1 Experiments (`Baseline`, `Var 1a`, `Var 1b`)

```bash
# Baseline: 30% train split, no LayerNorm
python -u run_step1_baseline.py --output-dir outputs/step1_tf03_noln \
  --seeds 42 123 456 --train-frac 0.30 --no-layernorm \
  --steps 25000 --weight-decay 1.0 --lr 1e-3

# Variation 1a: 30% train split + Pre-Norm LayerNorm
python -u run_step1_baseline.py --output-dir outputs/var1a_tf03_ln \
  --seeds 42 123 456 --train-frac 0.30 --use-layernorm \
  --steps 25000 --weight-decay 1.0 --lr 1e-3

# Variation 1b (Stage 2 Anchor): 25% train split + Pre-Norm LayerNorm
python -u run_step1_baseline.py --output-dir outputs/var1b_tf025_ln \
  --seeds 42 123 456 --train-frac 0.25 --use-layernorm \
  --steps 25000 --weight-decay 1.0 --lr 1e-3

```

### 3. Run Stage 2 Suite (`Var 2a`, `Var 2b`, `Var 3`) & Cross-Variation Comparison

```bash
# Launch sequential suite in headless background mode with checkpoint resume
nohup /share/apps/pyenv/py3.9/bin/python -u run_var2_var3_suite.py --resume >> var2_var3.log 2>&1 &

# Monitor running suite PID
cat outputs/var2_var3_suite.pid 2>/dev/null && ps -p $(cat outputs/var2_var3_suite.pid) || echo "Suite finished or not running"

# Aggregate summary tables and generate cross-variation comparison figures
/share/apps/pyenv/py3.9/bin/python -u compare_variations.py

```

---

## Consolidated Results Summary (Mean ± Std, $n = 3$ Seeds)

| Configuration                       | Params  | $T_{\text{mem}}$ (`Train >= 99%`) | $T_{\text{grok}}$ (`Test >= 95%`) | Final Test Acc  | Final Test CE Loss    | Weight Norm (`Peak → Final`) | Slingshot Count | Max Post-Grok Grad Norm | 1D DFT Gini (`Mem → Final`) | 2D DFT Gini (`Mem → Final`) |
| ----------------------------------- | ------- | --------------------------------- | --------------------------------- | --------------- | --------------------- | ---------------------------- | --------------- | ----------------------- | --------------------------- | --------------------------- |
| **Baseline** (`tf=0.30, No LN`)     | 222,848 | 22,800 _(1/3)_                    | N/A _(0/3)_                       | 0.4074 ± 0.0479 | 3.8818 ± 1.4524       | 41.76 → 41.01                | N/A             | N/A                     | 0.335 → 0.468               | 0.691 → 0.759               |
| **Var 1a** (`tf=0.30, LN`)          | 223,616 | 100 ± 0                           | 2,417 ± 413                       | 1.0000 ± 0.0000 | 9.71e-6 ± 7.21e-6     | 36.04 → 32.69                | —               | —                       | 0.077 → 0.544               | 0.817 → 0.983               |
| **Var 1b (Anchor)** (`tf=0.25, LN`) | 223,616 | 100 ± 0                           | 6,867 ± 1,366                     | 0.9997 ± 0.0002 | 5.45e-3 ± 4.41e-3     | 38.08 → 30.64                | 2.33 ± 0.47     | 51.26 ± 8.88            | 0.062 → 0.528               | 0.813 → 0.931               |
| **Var 2a** (`+ Dropout 0.1`)        | 223,616 | 100 ± 0                           | **683 ± 85**                      | 0.9950 ± 0.0022 | 1.95e-2 ± 1.00e-2     | **27.40 → 25.56**            | **0.00 ± 0.00** | 2.07 ± 0.17             | 0.084 → **0.717**           | 0.810 → **0.984**           |
| **Var 2b** (`+ MLP Act L2 1e-3`)    | 223,616 | 100 ± 0                           | 6,183 ± 818                       | 1.0000 ± 0.0000 | **3.90e-4 ± 3.34e-4** | 38.63 → 30.91                | 3.00 ± 0.82     | 27.02 ± 21.55           | 0.063 → 0.570               | 0.813 → 0.971               |
| **Var 3** (`+ SAM rho=0.05`)        | 223,616 | 100 ± 0                           | **3,233 ± 225**                   | 1.0000 ± 0.0000 | 4.62e-3 ± 1.26e-3     | **29.39 → 28.26**            | 1.00 ± 1.41     | **0.57 ± 0.21**         | 0.089 → **0.737**           | 0.769 → **0.991**           |

### Key Takeaways

- **Normalization Enables Weight-Decay-Driven Circuit Pruning:** Without `LayerNorm` (`Baseline`), `AdamW` weight decay cannot induce radial scale collapse, preventing Fourier circuit formation within `25,000` steps.
- **Stochastic Dropout (`Var 2a`) Dramatically Accelerates Generalization & Eliminates Slingshots:** Disrupting co-adapted memorization pathways compresses the memorization plateau from `6,767` to `583` steps (`11.6×` faster) and eliminates post-grokking validation dips (`min_post_grok_val_acc = 0.9758 ± 0.0053`, `slingshot_count = 0.00`).
- **Sharpness-Aware Minimization (`Var 3`) Produces the Cleanest Spectral Circuits & Smoothest Post-Transition Trajectories:** Penalizing high-curvature basins cuts $T_{\text{grok}}$ by `2.12×`, suppresses post-grokking gradient norms by `90×` (`0.57` vs. `51.26`), and concentrates embedding energy onto sparse modular harmonics (`1D Gini = 0.737`, `2D Gini = 0.991`).
- **Mild Activation L2 (`Var 2b`) Alone Does Not Prevent Slingshots:** While `activation_l2_weight = 1e-3` achieves the lowest steady-state test loss (`3.90e-4`), post-grokking gradient spikes (`27.02 ± 21.55`) and slingshot oscillations (`3.00 ± 0.82`) persist.

---

## Generated Output Artifacts

Each variation directory (`outputs/<variation_name>/`) contains:

- `metrics_seed{42,123,456}.csv` & `metrics_all_seeds.csv` — Step-by-step loss, accuracy, weight $\ell_2$ norm, gradient norm, and wall-clock telemetry.
- `forensics_seed{42,123,456}.json` & `forensics_all_seeds.json` — 1D/2D DFT spectral concentration metrics at memorization and final checkpoints.
- `summary_all_seeds.json` & `summary_all_seeds.csv` — Aggregated Mean ± Std statistics across all seeds.
- `step1_grokking_curves.png` & `step1_fourier_spectrum.png` — Phase transition dynamics and 1D/2D Fourier spectrum visualizations.
- `outputs/variation_comparison/` — Cross-variation comparison tables (`comparison_summary.csv/json`) and multi-variation plots (`comparison_grokking_and_wnorm.png`, `comparison_slingshot_stability.png`, `comparison_fourier_sparsity.png`).

```

```
