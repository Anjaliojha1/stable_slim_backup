"""
run_experiments.py
------------------
Production-quality orchestrator for Hybrid Lyapunov inference grid search.

Key design decisions vs. the original sweep:
  - BASE range extended to [0.3, 0.45, 0.60, 0.75, 0.85] to straddle the
    full confidence CDF (empirical avg ≈ 0.54, so we need values well below
    AND well above to force routing variation)
  - ALPHA range increased to [0.5, 1.5, 3.0, 5.0] — original [0.05, 0.15]
    was 10-100x too small to move the threshold meaningfully given observed
    debt magnitudes (~2-5 units)
  - BETA range increased to [0.3, 1.0, 2.0, 4.0] — same reasoning
  - Total: 5 × 4 × 4 = 80 experiments (configurable via QUICK_MODE)
  - Results saved to results/phase2/ with param-tagged filenames
  - Combines all summary JSONs into a ranked DataFrame after completion

Usage:
    python run_experiments.py                # full run (80 experiments)
    python run_experiments.py --quick        # reduced sweep for debugging (12 experiments)
    python run_experiments.py --samples 200  # override NUM_SAMPLES
    python run_experiments.py --lam 0.4      # override tradeoff lambda
    python run_experiments.py --analyze-only # reload & re-analyze existing results
"""

import os
import sys
import json
import time
import argparse
import subprocess
from itertools import product
from pathlib import Path
from datetime import datetime
from typing import Optional

import pandas as pd


# ── Output directory ────────────────────────────────────────────────────────
RESULTS_DIR = Path("results") / "phase2_model2"

# ── Tradeoff score: accuracy - λ * full_model_pct ──────────────────────────
# λ = 0.3 weights 1% compute reduction as worth 0.3% accuracy.
# Chosen to reflect the real cost on battery-constrained edge devices.
DEFAULT_LAMBDA = 0.3

# ── Search spaces ───────────────────────────────────────────────────────────
#
# Why these ranges?
#
#   BASE: Must span below the 10th and above the 90th percentile of your
#         confidence distribution. Empirical avg = 0.54 → we use [0.30 … 0.85].
#         Original [0.5, 0.6, 0.7] sat entirely within the flat middle of the CDF.
#
#   ALPHA: Debt accumulates to ~2–8 units over 50 samples. For threshold to
#          shift by ±0.1 (enough to move 5+ samples across boundary), you need
#          ALPHA * debt ≥ 0.1 → ALPHA ≥ 0.1/8 ≈ 0.012. We widen to [0.5–5.0]
#          to explore regime changes for stress experiments.
#
#   BETA:  Same reasoning as ALPHA. Original values were negligible.
#
FULL_SEARCH_SPACE = {
    "base"  : [0.30, 0.45, 0.60, 0.75, 0.85],
    "alpha" : [0.5, 1.5, 3.0, 5.0],
    "beta"  : [0.3, 1.0, 2.0, 4.0],
}

# Quick mode: smaller grid for debugging (3 × 2 × 2 = 12 experiments)
QUICK_SEARCH_SPACE = {
    "base"  : [0.30, 0.50, 0.75],
    "alpha" : [1.0,  3.0],
    "beta"  : [1.0,  3.0],
}


# ═══════════════════════════════════════════════════════════════════════════
# Experiment runner
# ═══════════════════════════════════════════════════════════════════════════

def run_single_experiment(
    base        : float,
    alpha       : float,
    beta        : float,
    num_samples : int,
    run_index   : int,
    total_runs  : int,
) -> Optional[dict]:
    """
    Launch inference.py as a subprocess with overridden hyperparameters
    passed via environment variables.

    inference.py uses a timestamp-based experiment_id, so we cannot predict
    the output filename in advance. Instead we snapshot the directory before
    and after the subprocess call and pick up the newly created summary file.

    Returns the loaded summary dict on success, None on failure.
    """
    out_dir = str(RESULTS_DIR)

    print(f"\n{'─'*65}")
    print(f"  [{run_index}/{total_runs}]  BASE={base}  ALPHA={alpha}  BETA={beta}")
    print(f"  SAMPLES={num_samples}  OUT='{out_dir}'")
    print(f"{'─'*65}")

    # ── Snapshot existing summary files before the run ─────────────────────
    existing = set(RESULTS_DIR.glob("*_summary.json"))

    env = os.environ.copy()
    env["STABLE_SLIM_BASE"]    = str(base)
    env["STABLE_SLIM_ALPHA"]   = str(alpha)
    env["STABLE_SLIM_BETA"]    = str(beta)
    env["STABLE_SLIM_SAMPLES"] = str(num_samples)
    env["STABLE_SLIM_OUT_DIR"] = out_dir

    t_start = time.perf_counter()

    try:
        result = subprocess.run(
            [sys.executable, "inference.py"],
            env            = env,
            text           = True,
            capture_output = True,
            timeout        = 600,   # 10-min hard limit per experiment
        )
    except subprocess.TimeoutExpired:
        print(f"  [TIMEOUT]  Experiment exceeded 10-min limit — skipping.")
        return None
    except Exception as exc:
        print(f"  [ERROR]    subprocess failed: {exc}")
        return None

    elapsed = time.perf_counter() - t_start

    if result.returncode != 0:
        print(f"  [FAILED]   returncode={result.returncode}")
        print(f"  stderr:\n{result.stderr[-800:]}")   # last 800 chars
        return None

    print(f"  [OK]  {elapsed:.1f}s")

    # ── ✅ FIX: Discover the new summary file by diffing the directory ──────
    # inference.py uses a timestamp-based run ID (run_YYYYMMDD_HHMMSS), so we
    # cannot predict the filename. We find whichever *_summary.json is new.
    after   = set(RESULTS_DIR.glob("*_summary.json"))
    new_files = after - existing

    if not new_files:
        print(f"  [WARN]  No new summary file found in {RESULTS_DIR} after run.")
        return None

    if len(new_files) > 1:
        # Shouldn't happen in normal operation, but pick the newest to be safe
        summary_path = max(new_files, key=lambda p: p.stat().st_mtime)
        print(f"  [WARN]  Multiple new summary files found — using newest: {summary_path.name}")
    else:
        summary_path = next(iter(new_files))

    print(f"  [Summary]  {summary_path.name}")

    with open(summary_path) as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════
# Results aggregation
# ═══════════════════════════════════════════════════════════════════════════

def load_all_summaries(results_dir: Path) -> pd.DataFrame:
    """
    Load every *_summary.json from results_dir into a flat DataFrame.
    Each row = one experiment. Nested config fields are flattened.
    """
    records = []

    for path in sorted(results_dir.glob("*_summary.json")):
        with open(path) as f:
            data = json.load(f)

        cfg     = data.get("config", {})
        metrics = data.get("summary_metrics", {})
        ctrl    = cfg.get("controller", {})

        row = {
            "run_id"          : data.get("experiment_id", path.stem),
            "timestamp"       : data.get("timestamp", ""),
            # hyperparameters
            "BASE"            : cfg.get("base_threshold"),
            "ALPHA"           : cfg.get("alpha"),
            "BETA"            : cfg.get("beta"),
            "num_samples"     : cfg.get("num_samples"),
            # controller params
            "cost_early"      : ctrl.get("cost_early"),
            "cost_full"       : ctrl.get("cost_full"),
            "accuracy_decay"  : ctrl.get("accuracy_decay"),
            "energy_decay"    : ctrl.get("energy_decay"),
            "accuracy_penalty": ctrl.get("accuracy_penalty"),
            # summary metrics (all flattened)
            **metrics,
        }
        records.append(row)

    if not records:
        print("[WARN]  No summary files found — returning empty DataFrame.")
        return pd.DataFrame()

    return pd.DataFrame(records)


def compute_tradeoff_score(df: pd.DataFrame, lam: float) -> pd.DataFrame:
    """
    score = accuracy_pct - λ * full_model_pct

    Higher score = better accuracy-efficiency tradeoff.
    λ controls how harshly we penalize compute usage.
    """
    df = df.copy()
    df["tradeoff_score"] = df["accuracy_pct"] - lam * df["full_model_pct"]
    return df


def print_rankings(df: pd.DataFrame, lam: float) -> None:
    """Print the three ranked tables to stdout."""

    DISPLAY_COLS = [
        "run_id", "BASE", "ALPHA", "BETA",
        "accuracy_pct", "full_model_pct",
        "early_exit_pct", "avg_confidence", "avg_dynamic_threshold",
        "final_accuracy_debt", "final_energy_deficit",
    ]

    # Keep only columns that actually exist (guards against missing keys)
    cols = [c for c in DISPLAY_COLS if c in df.columns]

    sep = "═" * 110

    print(f"\n{sep}")
    print(f"  GRID SEARCH RESULTS  —  {len(df)} experiments  —  λ={lam}")
    print(sep)

    # ── Top 5 by accuracy ─────────────────────────────────────────────────
    print(f"\n  TOP 5 BY ACCURACY")
    print(f"  {'─'*108}")
    top_acc = df.nlargest(5, "accuracy_pct")[cols]
    print(top_acc.to_string(index=False))

    # ── Top 5 lowest compute ───────────────────────────────────────────────
    print(f"\n  TOP 5 LOWEST COMPUTE  (lowest full_model_pct)")
    print(f"  {'─'*108}")
    top_eff = df.nsmallest(5, "full_model_pct")[cols]
    print(top_eff.to_string(index=False))

    # ── Best tradeoff ──────────────────────────────────────────────────────
    print(f"\n  BEST TRADEOFF  (score = accuracy - {lam} × full_model_pct)")
    print(f"  {'─'*108}")
    df_scored     = compute_tradeoff_score(df, lam)
    tradeoff_cols = [c for c in cols + ["tradeoff_score"] if c in df_scored.columns]
    top_tradeoff  = df_scored.nlargest(5, "tradeoff_score")[tradeoff_cols]
    print(top_tradeoff.to_string(index=False))

    print(f"\n{sep}\n")


def diagnose_variance(df: pd.DataFrame) -> None:
    """
    Print a quick statistical diagnosis — flags if results are still
    suspiciously uniform after running the improved search space.
    """
    print("  VARIANCE DIAGNOSIS")
    print(f"  {'─'*60}")

    key_metrics = [
        "accuracy_pct", "full_model_pct",
        "avg_confidence", "avg_dynamic_threshold",
    ]
    for col in key_metrics:
        if col not in df.columns:
            continue
        std  = df[col].std()
        rng  = df[col].max() - df[col].min()
        flag = "⚠️  LOW VARIANCE" if std < 1.0 else "✓"
        print(f"  {col:<30}  std={std:6.3f}  range={rng:6.3f}  {flag}")

    print()

    # Most impactful parameter — shows which knob actually moves accuracy
    for param in ["BASE", "ALPHA", "BETA"]:
        if param not in df.columns:
            continue
        grouped = df.groupby(param)["accuracy_pct"].mean()
        spread  = grouped.max() - grouped.min()
        print(f"  Accuracy spread across {param} values: {spread:.3f}%")

    print()


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grid search orchestrator for Stable-Slim inference.py"
    )
    parser.add_argument(
        "--quick",
        action = "store_true",
        help   = "Use reduced search space for fast debugging (12 runs instead of 80)"
    )
    parser.add_argument(
        "--samples",
        type    = int,
        default = 500,
        help    = "NUM_SAMPLES per experiment (default: 500, use 20 for smoke-test)"
    )
    parser.add_argument(
        "--lam",
        type    = float,
        default = DEFAULT_LAMBDA,
        help    = f"Tradeoff lambda (default: {DEFAULT_LAMBDA})"
    )
    parser.add_argument(
        "--analyze-only",
        action = "store_true",
        help   = "Skip running experiments; just reload and re-analyze existing results"
    )
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> None:
    args = parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    search_space = QUICK_SEARCH_SPACE if args.quick else FULL_SEARCH_SPACE
    combos       = list(product(
        search_space["base"],
        search_space["alpha"],
        search_space["beta"],
    ))
    total      = len(combos)
    mode_label = "QUICK" if args.quick else "FULL"

    print(f"\n{'█'*65}")
    print(f"  STABLE-SLIM GRID SEARCH  [{mode_label}]")
    print(f"  Experiments  : {total}")
    print(f"  BASE values  : {search_space['base']}")
    print(f"  ALPHA values : {search_space['alpha']}")
    print(f"  BETA values  : {search_space['beta']}")
    print(f"  Samples/run  : {args.samples}")
    print(f"  Output dir   : {RESULTS_DIR}")
    print(f"  Lambda (λ)   : {args.lam}")
    print(f"  Timestamp    : {datetime.now().isoformat()}")
    print(f"{'█'*65}\n")

    # ── Run experiments ────────────────────────────────────────────────────
    if not args.analyze_only:
        failed = []

        for idx, (base, alpha, beta) in enumerate(combos, start=1):
            result = run_single_experiment(
                base        = base,
                alpha       = alpha,
                beta        = beta,
                num_samples = args.samples,
                run_index   = idx,
                total_runs  = total,
            )
            if result is None:
                failed.append((base, alpha, beta))

        print(f"\n{'█'*65}")
        print(f"  ALL EXPERIMENTS COMPLETE")
        print(f"  Succeeded : {total - len(failed)} / {total}")
        if failed:
            print(f"  Failed    : {len(failed)}")
            for f in failed:
                print(f"    BASE={f[0]}  ALPHA={f[1]}  BETA={f[2]}")
        print(f"{'█'*65}\n")

    # ── Load and aggregate results ─────────────────────────────────────────
    print(f"[Aggregating]  Loading summaries from {RESULTS_DIR} …")
    df = load_all_summaries(RESULTS_DIR)

    if df.empty:
        print("[ERROR]  No results found. Check that inference.py ran successfully.")
        sys.exit(1)

    print(f"[Aggregating]  Loaded {len(df)} experiment records.\n")

    # ── Diagnosis ──────────────────────────────────────────────────────────
    diagnose_variance(df)

    # ── Rankings ──────────────────────────────────────────────────────────
    print_rankings(df, lam=args.lam)

    # ── Save combined CSV ──────────────────────────────────────────────────
    df_scored = compute_tradeoff_score(df, args.lam)
    df_scored = df_scored.sort_values("tradeoff_score", ascending=False)

    csv_path = RESULTS_DIR / "combined_results.csv"
    df_scored.to_csv(csv_path, index=False)
    print(f"[Saved]  Combined results → {csv_path}")

    top_acc_path = RESULTS_DIR / "top_accuracy.csv"
    df.nlargest(10, "accuracy_pct").to_csv(top_acc_path, index=False)
    print(f"[Saved]  Top accuracy     → {top_acc_path}")

    top_eff_path = RESULTS_DIR / "top_efficiency.csv"
    df.nsmallest(10, "full_model_pct").to_csv(top_eff_path, index=False)
    print(f"[Saved]  Top efficiency   → {top_eff_path}")

    top_tradeoff_path = RESULTS_DIR / "top_tradeoff.csv"
    df_scored.nlargest(10, "tradeoff_score").to_csv(top_tradeoff_path, index=False)
    print(f"[Saved]  Top tradeoff     → {top_tradeoff_path}\n")

    print(f"[Done]  All outputs in: {RESULTS_DIR}\n")


if __name__ == "__main__":
    main()