from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List

from compare_variations import ensure_consolidated_artifacts, run_comparison


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sequential HPC launcher for Variations 2a (Dropout), 2b (Act L2), and 3 (SAM)."
    )
    parser.add_argument("--python", type=str, default=sys.executable)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--act-l2", type=float, default=1e-3)
    parser.add_argument("--sam-rho", type=float, default=0.05)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    out_root = Path("outputs")
    out_root.mkdir(parents=True, exist_ok=True)
    suite_pid = out_root / "var2_var3_suite.pid"
    suite_pid.write_text(f"{os.getpid()}\n", encoding="utf-8")

    # Backfill var1b consolidated artifacts upfront (no retraining)
    var1b_dir = Path("outputs/var1b_tf025_ln")
    if var1b_dir.exists():
        print(f"[SUITE] Ensuring consolidated artifacts exist for anchor {var1b_dir} ...", flush=True)
        ensure_consolidated_artifacts(var1b_dir, args.seeds)

    base_flags = [
        args.python,
        "-u",
        "run_step1_baseline.py",
        "--seeds",
        *[str(s) for s in args.seeds],
        "--train-frac",
        "0.25",
        "--steps",
        str(args.steps),
        "--weight-decay",
        "1.0",
        "--lr",
        "1e-3",
        "--resume" if args.resume else "--no-resume",
    ]

    jobs: List[tuple[str, List[str]]] = [
        (
            "Variation 2a (Dropout=0.1)",
            base_flags + ["--output-dir", "outputs/var2a_dropout01", "--dropout", str(args.dropout)],
        ),
        (
            "Variation 2b (MLP Activation L2=1e-3)",
            base_flags
            + ["--output-dir", "outputs/var2b_act_l2", "--activation-l2-weight", str(args.act_l2)],
        ),
        (
            "Variation 3 (SAM rho=0.05)",
            base_flags
            + ["--output-dir", "outputs/var3_sam", "--use-sam", "--sam-rho", str(args.sam_rho)],
        ),
    ]

    t0 = time.perf_counter()
    try:
        for name, cmd in jobs:
            print("=" * 72, flush=True)
            print(f"[SUITE] Launching {name}", flush=True)
            print(f"[SUITE] CMD: {' '.join(cmd)}", flush=True)
            print("=" * 72, flush=True)
            subprocess.run(cmd, check=True)

        print("=" * 72, flush=True)
        print("[SUITE] All variations finished. Running cross-variation comparison ...", flush=True)
        run_comparison(Path("outputs/variation_comparison"), args.seeds)
        print(f"[SUITE] Complete in {time.perf_counter() - t0:.1f}s.", flush=True)
    finally:
        if suite_pid.exists():
            suite_pid.unlink()


if __name__ == "__main__":
    main()