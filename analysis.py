"""
analysis.py  —  Stable-SLIM Research Experimental Analysis Pipeline
------------------------------------------------------------------------
Loads all JSON/CSV experiment outputs, extracts metrics, generates
paper-quality plots, and produces a final comparison CSV.

Usage:
    python analysis.py --results_dir results/ --plots_dir results/plots/

Outputs:
    results/plots/
        A_static_vs_dynamic_bar.png / .pdf
        B_alpha_beta_lineplot.png   / .pdf
        C_tradeoff_curve.png        / .pdf
        D_threshold_histogram.png   / .pdf
        E_timeseries.png            / .pdf
    results/final_comparison.csv
    (stdout) Improvement summary printed to console
"""

import os
import sys
import json
import glob
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path

matplotlib.rcParams.update({
    "figure.dpi"        : 150,
    "savefig.dpi"       : 300,
    "font.size"         : 11,
    "axes.titlesize"    : 13,
    "axes.labelsize"    : 12,
    "xtick.labelsize"   : 10,
    "ytick.labelsize"   : 10,
    "legend.fontsize"   : 10,
    "figure.titlesize"  : 14,
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    "axes.grid"         : True,
    "grid.alpha"        : 0.3,
    "grid.linestyle"    : "--",
})

warnings.filterwarnings("ignore")


# ═══════════════════════════════════════════════════════════════════════════════
# 1.  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════

SUMMARY_KEYS = [
    "accuracy_pct",
    "early_exit_pct",
    "full_model_pct",
    "avg_latency_s",
    "mean_dyn_threshold",
    "std_dyn_threshold",
    "override_fire_pct",
    "mean_confidence",
    "mean_p_full",
    "total_samples",
    "correct_count",
]

CONFIG_KEYS = [
    "base_threshold",
    "threshold_alpha",
    "threshold_beta",
    "num_samples",
    "accuracy_override_debt",
]


def _safe_get(d: dict, *keys, default=None):
    """Nested dict lookup with fallback."""
    for k in keys:
        if not isinstance(d, dict):
            return default
        d = d.get(k, {})
    return d if d != {} else default


def load_json_run(path: str) -> dict | None:
    """
    Load a single *_full.json experiment file and flatten it into a
    one-row dict with all metrics needed for analysis.
    """
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception as e:
        print(f"  [WARN] Could not load {path}: {e}")
        return None

    cfg     = data.get("config", {})
    metrics = data.get("summary_metrics", {})
    steps   = data.get("per_step_log", [])

    row = {"source_file": os.path.basename(path)}

    # ── Config fields ──────────────────────────────────────────────────────
    for k in CONFIG_KEYS:
        row[k] = cfg.get(k, None)

    # ── Summary metrics ────────────────────────────────────────────────────
    for k in SUMMARY_KEYS:
        row[k] = metrics.get(k, None)

    # ── Derived: threshold type label ──────────────────────────────────────
    alpha = row.get("threshold_alpha")
    beta  = row.get("threshold_beta")
    if alpha is None and beta is None:
        row["threshold_type"] = "static"
        row["alpha_beta_label"] = "static"
    else:
        row["threshold_type"] = "dynamic"
        row["alpha_beta_label"] = f"α={alpha} β={beta}"

    # ── Per-step log (kept for time-series plots) ──────────────────────────
    row["_steps"] = steps

    return row


def load_csv_run(path: str) -> dict | None:
    """
    Load a *_summary.csv or phase3_*.csv aggregate row.
    Used as fallback when full JSON is not available.
    Produces a partial row (no per-step data).
    """
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"  [WARN] Could not load {path}: {e}")
        return None

    rows = []
    for _, r in df.iterrows():
        row = dict(r)
        row["source_file"] = os.path.basename(path)
        row["_steps"] = []
        # Normalise column names to match JSON schema
        rename = {
            "accuracy"        : "accuracy_pct",
            "avg_latency"     : "avg_latency_s",
            "early_exit_ratio": "early_exit_pct",   # will scale ×100 below
            "full_model_ratio": "full_model_pct",
        }
        for old, new in rename.items():
            if old in row:
                row[new] = row.pop(old)
        # Ratios → percentages
        for pct_col in ("early_exit_pct", "full_model_pct"):
            if pct_col in row and row[pct_col] is not None:
                if row[pct_col] <= 1.0:
                    row[pct_col] = row[pct_col] * 100
        # Threshold label
        alpha = row.get("threshold_alpha", None)
        beta  = row.get("threshold_beta",  None)
        if alpha is None and beta is None:
            row["threshold_type"] = "static"
            row["alpha_beta_label"] = "static"
        else:
            row["threshold_type"] = "dynamic"
            row["alpha_beta_label"] = f"α={alpha} β={beta}"
        rows.append(row)
    return rows  # CSV may contain multiple runs


def load_all_runs(results_dir: str) -> pd.DataFrame:
    """
    Scan `results_dir` for all *_full.json files (preferred) and
    aggregate CSVs (fallback). Return a DataFrame with one row per run.
    """
    records = []

    # Primary: full JSON files
    json_files = sorted(glob.glob(os.path.join(results_dir, "*_full.json")))
    print(f"[Load] Found {len(json_files)} full JSON run(s) in '{results_dir}'")
    for p in json_files:
        r = load_json_run(p)
        if r:
            records.append(r)

    # Fallback: aggregate CSVs (only if no JSONs found)
    if not records:
        csv_files = sorted(glob.glob(os.path.join(results_dir, "*.csv")))
        print(f"[Load] No JSONs found — trying {len(csv_files)} CSV file(s)")
        for p in csv_files:
            rows = load_csv_run(p)
            if rows:
                records.extend(rows if isinstance(rows, list) else [rows])

    if not records:
        sys.exit("[ERROR] No valid experiment files found. Check --results_dir.")

    df = pd.DataFrame(records)
    print(f"[Load] Loaded {len(df)} run(s) total.\n")
    return df

def filter_runs_for_paper(df: pd.DataFrame) -> pd.DataFrame:
    """
    Paper-quality filtering:
    - Static: only num_samples == 1000
    - Dynamic: num_samples == 1000 AND override_fire_pct < 10
    """

    original_len = len(df)

    if "threshold_type" in df.columns:
        static_df = df[df["threshold_type"] == "static"]
        dynamic_df = df[df["threshold_type"] == "dynamic"]

        # ✅ Static baseline (fair comparison)
        if "num_samples" in static_df.columns:
            static_df = static_df[
                (static_df["num_samples"] == 1000)
            ]

        # ✅ Dynamic (only stable runs)
        dynamic_df = dynamic_df[
            (dynamic_df["num_samples"] == 1000) &
            (dynamic_df["override_fire_pct"].fillna(0) < 10)
        ]

        df = pd.concat([static_df, dynamic_df], ignore_index=True)

    print(f"[Filter] Kept {len(df)} / {original_len} runs after filtering")
    print("         Static: num_samples=1000")
    print("         Dynamic: num_samples=1000 AND override_fire_pct < 10\n")

    if len(df) == 0:
        print("[WARNING] No runs left after filtering — check experiments!\n")

    return df

# ═══════════════════════════════════════════════════════════════════════════════
# 2.  METRIC EXTRACTION & COMPARISON TABLE
# ═══════════════════════════════════════════════════════════════════════════════

def build_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a clean, paper-ready comparison DataFrame grouped by
    (threshold_type, alpha_beta_label, num_samples).
    """
    group_cols = ["threshold_type", "alpha_beta_label", "num_samples"]
    agg_cols   = [
        "accuracy_pct", "early_exit_pct", "full_model_pct",
        "avg_latency_s", "mean_dyn_threshold", "std_dyn_threshold",
        "override_fire_pct", "mean_confidence", "mean_p_full",
    ]

    # Keep only columns that actually exist
    agg_cols = [c for c in agg_cols if c in df.columns]
    valid    = [c for c in group_cols if c in df.columns]

    agg_dict = {c: "mean" for c in agg_cols}
    agg_dict["source_file"] = "count"

    table = df.groupby(valid, dropna=False).agg(agg_dict).reset_index()
    table.rename(columns={"source_file": "run_count"}, inplace=True)
    return table


def compute_improvements(df: pd.DataFrame) -> dict:
    """
    Compare dynamic vs static threshold runs.
    Returns a dict with percentage improvement figures.
    """
    static  = df[df["threshold_type"] == "static"]
    dynamic = df[df["threshold_type"] == "dynamic"]

    if static.empty or dynamic.empty:
        print("[WARN] Cannot compute improvements: need both static and dynamic runs.")
        return {}

    def safe_mean(subset, col):
        if col not in subset.columns:
            return np.nan
        return subset[col].dropna().mean()

    s_acc   = safe_mean(static,  "accuracy_pct")
    d_acc   = safe_mean(dynamic, "accuracy_pct")
    s_ee    = safe_mean(static,  "early_exit_pct")
    d_ee    = safe_mean(dynamic, "early_exit_pct")
    s_lat   = safe_mean(static,  "avg_latency_s")
    d_lat   = safe_mean(dynamic, "avg_latency_s")

    impr = {
        "static_accuracy"      : s_acc,
        "dynamic_accuracy"     : d_acc,
        "accuracy_delta"       : d_acc - s_acc if not np.isnan(d_acc + s_acc) else np.nan,
        "static_early_exit"    : s_ee,
        "dynamic_early_exit"   : d_ee,
        "early_exit_increase"  : d_ee - s_ee if not np.isnan(d_ee + s_ee) else np.nan,
        "static_latency"       : s_lat,
        "dynamic_latency"      : d_lat,
        "latency_reduction_pct": 100 * (s_lat - d_lat) / s_lat
                                  if (not np.isnan(s_lat + d_lat) and s_lat > 0)
                                  else np.nan,
    }
    return impr


def print_improvement_summary(impr: dict):
    """Print the clean paper-style improvement summary."""
    if not impr:
        return

    def fmt(v, unit=""):
        return f"{v:.2f}{unit}" if not np.isnan(v) else "N/A"

    print("\n" + "═" * 70)
    print("  IMPROVEMENT SUMMARY: Dynamic vs Static Threshold")
    print("═" * 70)
    print(f"  Static  accuracy          : {fmt(impr['static_accuracy'], '%')}")
    print(f"  Dynamic accuracy          : {fmt(impr['dynamic_accuracy'], '%')}")
    print(f"  Accuracy delta            : {fmt(impr['accuracy_delta'], '%')}")
    print()
    print(f"  Static  early exit ratio  : {fmt(impr['static_early_exit'], '%')}")
    print(f"  Dynamic early exit ratio  : {fmt(impr['dynamic_early_exit'], '%')}")
    print(f"  Early exit increase       : {fmt(impr['early_exit_increase'], '%')}")
    print()
    print(f"  Static  avg latency       : {fmt(impr['static_latency'], 's')}")
    print(f"  Dynamic avg latency       : {fmt(impr['dynamic_latency'], 's')}")
    print(f"  Latency reduction         : {fmt(impr['latency_reduction_pct'], '%')}")
    print()

    ee  = impr["early_exit_increase"]
    acc = abs(impr["accuracy_delta"])
    lat = impr["latency_reduction_pct"]
    print(f"  ► Dynamic threshold improves early exit by {fmt(ee, '%')} while "
          f"maintaining accuracy within {fmt(acc, '%')} and "
          f"reducing latency by {fmt(lat, '%')}.")
    print("═" * 70 + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 3.  PLOT HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _save(fig: plt.Figure, plots_dir: str, stem: str):
    """Save figure as both PNG and PDF."""
    os.makedirs(plots_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(plots_dir, f"{stem}.{ext}")
        fig.savefig(p, bbox_inches="tight")
        print(f"  [Saved] {p}")
    plt.close(fig)


def _auto_colors(n: int):
    """Return n distinct colors from the default matplotlib cycle."""
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    return [cycle[i % len(cycle)] for i in range(n)]


# ═══════════════════════════════════════════════════════════════════════════════
# 4A.  BAR PLOT — Static vs Dynamic
# ═══════════════════════════════════════════════════════════════════════════════

def plot_static_vs_dynamic(df: pd.DataFrame, plots_dir: str):
    """
    Grouped bar chart comparing Static vs Dynamic across three metrics:
    Accuracy (%), Early Exit (%), Avg Latency (s).
    Each group of bars = one metric. Two bars per group = static / dynamic.
    """
    metrics = {
        "Accuracy (%)"    : "accuracy_pct",
        "Early Exit (%)"  : "early_exit_pct",
        "Avg Latency (s)" : "avg_latency_s",
    }

    static_rows  = df[df["threshold_type"] == "static"]
    dynamic_rows = df[df["threshold_type"] == "dynamic"]

    static_vals  = [static_rows[v].mean()  if v in static_rows.columns  else np.nan
                    for v in metrics.values()]
    dynamic_vals = [dynamic_rows[v].mean() if v in dynamic_rows.columns else np.nan
                    for v in metrics.values()]

    x      = np.arange(len(metrics))
    width  = 0.35
    colors = _auto_colors(2)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("Static vs Dynamic Threshold — Key Metrics", fontweight="bold")

    for ax, (label, col), sv, dv in zip(axes, metrics.items(), static_vals, dynamic_vals):
        bars = ax.bar(["Static", "Dynamic"], [sv, dv],
                      color=colors, width=0.5, edgecolor="white", linewidth=0.8)
        ax.set_title(label)
        ax.set_ylabel(label)
        # Annotate bar values
        for bar, val in zip(bars, [sv, dv]):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.01 * bar.get_height(),
                        f"{val:.2f}", ha="center", va="bottom", fontsize=10)
        ax.set_ylim(0, max(sv, dv) * 1.2 if not np.isnan(max(sv, dv)) else 1)

    fig.tight_layout()
    _save(fig, plots_dir, "A_static_vs_dynamic_bar")


# ═══════════════════════════════════════════════════════════════════════════════
# 4B.  LINE PLOT — Alpha / Beta Configs
# ═══════════════════════════════════════════════════════════════════════════════

def plot_alpha_beta_lineplot(df: pd.DataFrame, plots_dir: str):
    """
    Line plot: X-axis = alpha/beta config label, Y-axis = Accuracy and
    Early Exit %. Two lines on same axes (dual-y or twin axis).
    Only dynamic runs are included.
    """
    dyn = df[df["threshold_type"] == "dynamic"].copy()
    if dyn.empty:
        print("  [WARN] No dynamic runs found — skipping alpha/beta lineplot.")
        return

    # Aggregate by alpha_beta_label (mean across sample sizes)
    grp = dyn.groupby("alpha_beta_label")[
        ["accuracy_pct", "early_exit_pct"]
    ].mean().reset_index()

    labels   = grp["alpha_beta_label"].tolist()
    acc_vals = grp["accuracy_pct"].tolist()
    ee_vals  = grp["early_exit_pct"].tolist()
    x        = np.arange(len(labels))
    colors   = _auto_colors(2)

    fig, ax1 = plt.subplots(figsize=(9, 5))
    fig.suptitle("Effect of α / β Configuration on Accuracy & Early Exit Rate",
                 fontweight="bold")

    lns1 = ax1.plot(x, acc_vals, marker="o", color=colors[0],
                    linewidth=2, markersize=7, label="Accuracy (%)")
    ax1.set_ylabel("Accuracy (%)", color=colors[0])
    ax1.tick_params(axis="y", labelcolor=colors[0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_xlabel("α / β Configuration")

    ax2  = ax1.twinx()
    lns2 = ax2.plot(x, ee_vals, marker="s", color=colors[1],
                    linewidth=2, markersize=7, label="Early Exit (%)")
    ax2.set_ylabel("Early Exit Rate (%)", color=colors[1])
    ax2.tick_params(axis="y", labelcolor=colors[1])
    ax2.spines["right"].set_visible(True)

    # Combined legend
    lns  = lns1 + lns2
    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc="best")

    fig.tight_layout()
    _save(fig, plots_dir, "B_alpha_beta_lineplot")


# ═══════════════════════════════════════════════════════════════════════════════
# 4C.  TRADEOFF CURVE — Early Exit % vs Accuracy
# ═══════════════════════════════════════════════════════════════════════════════

def plot_tradeoff_curve(df: pd.DataFrame, plots_dir: str):
    """
    Scatter plot with one point per run.
    X = Early Exit (%), Y = Accuracy (%).
    Points are labelled with alpha/beta config.
    Static runs shown as distinct marker.
    This is the KEY paper figure.
    """
    if "early_exit_pct" not in df.columns or "accuracy_pct" not in df.columns:
        print("  [WARN] Missing columns for tradeoff curve — skipping.")
        return

    fig, ax = plt.subplots(figsize=(9, 6))
    fig.suptitle("Accuracy–Efficiency Tradeoff Curve", fontweight="bold")
    ax.set_xlabel("Early Exit Rate (%)")
    ax.set_ylabel("Accuracy (%)")

    static  = df[df["threshold_type"] == "static"]
    dynamic = df[df["threshold_type"] == "dynamic"]

    colors = _auto_colors(max(len(dynamic["alpha_beta_label"].unique()), 3) + 1)

    # Plot static runs
    if not static.empty:
        ax.scatter(static["early_exit_pct"], static["accuracy_pct"],
                   marker="X", s=120, color=colors[0], zorder=5,
                   label="Static threshold", edgecolors="black", linewidths=0.5)
        for _, row in static.iterrows():
            ax.annotate("static",
                        (row["early_exit_pct"], row["accuracy_pct"]),
                        textcoords="offset points", xytext=(6, 4),
                        fontsize=8, color=colors[0])

    # Plot dynamic runs, coloured by alpha/beta config
    for ci, (label, grp) in enumerate(dynamic.groupby("alpha_beta_label"), start=1):
        ax.scatter(grp["early_exit_pct"], grp["accuracy_pct"],
                   marker="o", s=90, color=colors[ci], zorder=5,
                   label=label, edgecolors="black", linewidths=0.5)
        for _, row in grp.iterrows():
            ax.annotate(f"n={int(row['num_samples'])}" if "num_samples" in row and
                        not np.isnan(row["num_samples"]) else "",
                        (row["early_exit_pct"], row["accuracy_pct"]),
                        textcoords="offset points", xytext=(6, -10),
                        fontsize=7, color=colors[ci])

    ax.legend(loc="best", framealpha=0.9)
    fig.tight_layout()
    _save(fig, plots_dir, "C_tradeoff_curve")


# ═══════════════════════════════════════════════════════════════════════════════
# 4D.  HISTOGRAM — Dynamic Threshold Distribution
# ═══════════════════════════════════════════════════════════════════════════════

def plot_threshold_histogram(df: pd.DataFrame, plots_dir: str):
    """
    Histogram of per-step dynamic threshold values pooled across all
    dynamic runs that have per-step logs. Falls back to a bar chart of
    mean ± std per config if no step data is available.
    """
    # Collect per-step threshold values from embedded step logs
    all_thresholds = []
    labels_map     = {}   # threshold_value list → label

    dyn = df[df["threshold_type"] == "dynamic"]
    for _, row in dyn.iterrows():
        steps = row.get("_steps", [])
        if steps:
            vals  = [s["dyn_threshold"] for s in steps if "dyn_threshold" in s]
            label = row.get("alpha_beta_label", "dynamic")
            labels_map.setdefault(label, []).extend(vals)
            all_thresholds.extend(vals)

    if not all_thresholds:
        # Fallback: bar chart of mean ± std
        print("  [INFO] No per-step threshold data — using mean ± std bar chart.")
        if "mean_dyn_threshold" not in dyn.columns:
            print("  [WARN] No threshold data available — skipping histogram.")
            return
        grp    = dyn.groupby("alpha_beta_label")[
            ["mean_dyn_threshold", "std_dyn_threshold"]
        ].mean().reset_index()
        colors = _auto_colors(len(grp))
        fig, ax = plt.subplots(figsize=(8, 5))
        fig.suptitle("Dynamic Threshold — Mean ± Std by Config", fontweight="bold")
        bars = ax.bar(grp["alpha_beta_label"], grp["mean_dyn_threshold"],
                      yerr=grp["std_dyn_threshold"], capsize=5,
                      color=colors, edgecolor="white")
        ax.set_ylabel("Mean Dynamic Threshold")
        ax.set_xlabel("α / β Config")
        ax.axhline(0.5, linestyle="--", linewidth=1, label="Base threshold (0.5)")
        ax.legend()
        fig.tight_layout()
        _save(fig, plots_dir, "D_threshold_histogram")
        return

    # Full per-step histogram
    colors = _auto_colors(len(labels_map) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Distribution of Dynamic Threshold Values", fontweight="bold")

    # Left: pooled histogram
    ax = axes[0]
    ax.hist(all_thresholds, bins=30, color=colors[0], edgecolor="white",
            linewidth=0.6)
    ax.axvline(0.5, linestyle="--", linewidth=1.2, label="Base (0.5)")
    ax.axvline(0.3, linestyle=":", linewidth=1.2, label="Min clamp (0.3)")
    ax.axvline(0.8, linestyle="-.", linewidth=1.2, label="Max clamp (0.8)")
    ax.set_xlabel("Dynamic Threshold Value")
    ax.set_ylabel("Frequency")
    ax.set_title("Pooled (all dynamic runs)")
    ax.legend(fontsize=9)

    # Right: per-config overlapping histograms
    ax2 = axes[1]
    for ci, (label, vals) in enumerate(labels_map.items()):
        ax2.hist(vals, bins=25, alpha=0.6, color=colors[ci], label=label,
                 edgecolor="white", linewidth=0.4)
    ax2.axvline(0.5, linestyle="--", linewidth=1.2)
    ax2.set_xlabel("Dynamic Threshold Value")
    ax2.set_ylabel("Frequency")
    ax2.set_title("Per α / β Config")
    ax2.legend(fontsize=9)

    fig.tight_layout()
    _save(fig, plots_dir, "D_threshold_histogram")


# ═══════════════════════════════════════════════════════════════════════════════
# 4E.  TIME-SERIES — Step vs dyn_threshold / accuracy_debt / energy_deficit
# ═══════════════════════════════════════════════════════════════════════════════

def plot_timeseries(df: pd.DataFrame, plots_dir: str):
    """
    For each run that has per-step log data, plot:
        Row 1: dyn_threshold over steps
        Row 2: accuracy_debt over steps
        Row 3: energy_deficit over steps
    One figure per run (or the first N runs if there are many).
    """
    dyn   = df[df["threshold_type"] == "dynamic"]
    runs  = [(row["alpha_beta_label"], row.get("num_samples", "?"), row["_steps"])
             for _, row in dyn.iterrows() if row.get("_steps")]

    if not runs:
        print("  [WARN] No per-step log data found — skipping time-series plots.")
        return

    MAX_RUNS = 6   # cap to avoid too many files
    colors   = _auto_colors(min(len(runs), MAX_RUNS))

    for ri, (label, n_samples, steps) in enumerate(runs[:MAX_RUNS]):
        steps_df = pd.DataFrame(steps)
        x        = steps_df["step"]

        # Determine which columns are available
        ts_cols = {
            "Dynamic Threshold" : "dyn_threshold",
            "Accuracy Debt"     : "accuracy_debt",
            "Energy Deficit"    : "energy_deficit",
        }
        ts_cols = {k: v for k, v in ts_cols.items() if v in steps_df.columns}
        n_rows  = len(ts_cols)

        if n_rows == 0:
            continue

        fig, axes = plt.subplots(n_rows, 1, figsize=(11, 3.5 * n_rows),
                                 sharex=True)
        if n_rows == 1:
            axes = [axes]

        fig.suptitle(f"Time-Series — {label} | n={n_samples}", fontweight="bold")

        for ax, (ylabel, col) in zip(axes, ts_cols.items()):
            ax.plot(x, steps_df[col], linewidth=1.4, color=colors[ri])
            ax.set_ylabel(ylabel)

            # Reference lines for threshold plot
            if col == "dyn_threshold":
                ax.axhline(0.5, linestyle="--", linewidth=1,   label="Base (0.5)")
                ax.axhline(0.3, linestyle=":",  linewidth=0.9, label="Min (0.3)")
                ax.axhline(0.8, linestyle="-.", linewidth=0.9, label="Max (0.8)")
                ax.legend(fontsize=8, loc="upper right")
                ax.set_ylim(0.2, 0.9)

            # Mark override events if present
            if col == "dyn_threshold" and "override_fired" in steps_df.columns:
                override_steps = steps_df[steps_df["override_fired"] == True]
                if not override_steps.empty:
                    ax.scatter(override_steps["step"],
                               override_steps["dyn_threshold"],
                               marker="v", s=60, zorder=5, label="Override fired")
                    ax.legend(fontsize=8, loc="upper right")

        axes[-1].set_xlabel("Inference Step")
        fig.tight_layout()

        safe_label = label.replace("=", "").replace(" ", "_")
        _save(fig, plots_dir, f"E_timeseries_{ri+1}_{safe_label}_n{n_samples}")


# ═══════════════════════════════════════════════════════════════════════════════
# 5.  SAMPLE-SIZE SCALING PLOT (bonus — useful for ablation)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_sample_size_scaling(df: pd.DataFrame, plots_dir: str):
    """
    Line plot: X = sample size, Y = accuracy and early exit %.
    One line per alpha/beta config. Shows whether results are stable
    across evaluation set sizes.
    """
    if "num_samples" not in df.columns:
        return

    dyn = df[df["threshold_type"] == "dynamic"].copy()
    if dyn.empty:
        return

    configs = dyn["alpha_beta_label"].unique()
    colors  = _auto_colors(len(configs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Scaling with Sample Size", fontweight="bold")

    for ci, cfg in enumerate(configs):
        grp = dyn[dyn["alpha_beta_label"] == cfg].sort_values("num_samples")
        ax1.plot(grp["num_samples"], grp["accuracy_pct"],
                 marker="o", linewidth=2, color=colors[ci], label=cfg)
        ax2.plot(grp["num_samples"], grp["early_exit_pct"],
                 marker="s", linewidth=2, color=colors[ci], label=cfg)

    for ax, ylabel in zip((ax1, ax2), ("Accuracy (%)", "Early Exit Rate (%)")):
        ax.set_xlabel("Number of Samples")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.legend(fontsize=9)

    fig.tight_layout()
    _save(fig, plots_dir, "F_sample_size_scaling")


# ═══════════════════════════════════════════════════════════════════════════════
# 6.  SAVE COMPARISON CSV
# ═══════════════════════════════════════════════════════════════════════════════

def save_comparison_csv(table: pd.DataFrame, results_dir: str):
    """Save the final comparison table to results/final_comparison.csv."""
    drop_cols = [c for c in table.columns if c.startswith("_")]
    out       = table.drop(columns=drop_cols, errors="ignore")
    path      = os.path.join(results_dir, "final_comparison.csv")
    out.to_csv(path, index=False, float_format="%.4f")
    print(f"[Saved] Comparison CSV → {path}")
    return path


# ═══════════════════════════════════════════════════════════════════════════════
# 7.  ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Stable-SLIM Research Analysis Pipeline"
    )
    parser.add_argument(
        "--results_dir", default="results",
        help="Directory containing *_full.json experiment outputs (default: results/)"
    )
    parser.add_argument(
        "--plots_dir", default="results/plots",
        help="Directory to save all plots (default: results/plots/)"
    )
    args = parser.parse_args()

    print("\n" + "═" * 70)
    print("  Stable-SLIM  |  Research Analysis Pipeline")
    print("═" * 70 + "\n")

    # ── Load data ──────────────────────────────────────────────────────────
    df = load_all_runs(args.results_dir)
    df = filter_runs_for_paper(df)

    # ── Build comparison table ─────────────────────────────────────────────
    table = build_comparison_table(df)
    print("[Table] Comparison table (grouped means):")
    display_cols = [c for c in table.columns if not c.startswith("_")]
    print(table[display_cols].to_string(index=False))
    print()

    # ── Compute and print improvements ────────────────────────────────────
    impr = compute_improvements(df)
    print_improvement_summary(impr)

    # ── Save comparison CSV ────────────────────────────────────────────────
    save_comparison_csv(table, args.results_dir)

    # ── Generate all plots ─────────────────────────────────────────────────
    print(f"\n[Plots] Saving to '{args.plots_dir}' ...\n")

    print("[Plot A] Static vs Dynamic bar chart")
    plot_static_vs_dynamic(df, args.plots_dir)

    print("[Plot B] Alpha/Beta line plot")
    plot_alpha_beta_lineplot(df, args.plots_dir)

    print("[Plot C] Accuracy–Efficiency tradeoff curve")
    plot_tradeoff_curve(df, args.plots_dir)

    print("[Plot D] Dynamic threshold histogram")
    plot_threshold_histogram(df, args.plots_dir)

    print("[Plot E] Time-series (dyn_threshold / accuracy_debt / energy_deficit)")
    plot_timeseries(df, args.plots_dir)

    print("[Plot F] Sample-size scaling (bonus ablation)")
    plot_sample_size_scaling(df, args.plots_dir)

    print("\n[Done] All outputs saved.\n")


if __name__ == "__main__":
    main()
