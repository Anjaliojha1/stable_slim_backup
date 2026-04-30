import os
import json
import pandas as pd
from pathlib import Path

# ✅ Correct directory (matches run_experiments.py)
RESULTS_DIR = Path("results") / "phase3"

# Same lambda as run_experiments.py
LAMBDA = 0.3


def load_all_summaries(results_dir):
    records = []

    for file in results_dir.glob("*_summary.json"):
        with open(file, "r") as f:
            data = json.load(f)

        config = data.get("config", {})
        metrics = data.get("summary_metrics", {})
        ctrl = config.get("controller", {})

        row = {
            "run_id": data.get("experiment_id"),

            # Hyperparameters
            "BASE": config.get("base_threshold"),
            "ALPHA": config.get("alpha"),
            "BETA": config.get("beta"),
            "num_samples": config.get("num_samples"),

            # Controller params
            "cost_early": ctrl.get("cost_early"),
            "cost_full": ctrl.get("cost_full"),
            "accuracy_decay": ctrl.get("accuracy_decay"),
            "energy_decay": ctrl.get("energy_decay"),
            "accuracy_penalty": ctrl.get("accuracy_penalty"),

            # Metrics
            "accuracy_pct": metrics.get("accuracy_pct"),
            "early_exit_pct": metrics.get("early_exit_pct"),
            "full_model_pct": metrics.get("full_model_pct"),
            "avg_confidence": metrics.get("avg_confidence"),
            "avg_dynamic_threshold": metrics.get("avg_dynamic_threshold"),

            # Controller state outputs
            "final_accuracy_debt": metrics.get("final_accuracy_debt"),
            "final_energy_deficit": metrics.get("final_energy_deficit"),
        }

        records.append(row)

    return pd.DataFrame(records)


def analyze(df):
    print("\n📊 TOTAL RUNS:", len(df))

    # ── Tradeoff score ─────────────────────────────
    df["tradeoff_score"] = df["accuracy_pct"] - LAMBDA * df["full_model_pct"]

    # ── Top Accuracy ──────────────────────────────
    print("\n🏆 TOP 5 by Accuracy:")
    print(df.sort_values(by="accuracy_pct", ascending=False).head(5))

    # ── Best Efficiency ───────────────────────────
    print("\n⚡ TOP 5 by Lowest Compute (Full Model %):")
    print(df.sort_values(by="full_model_pct").head(5))

    # ── Best Tradeoff ─────────────────────────────
    print(f"\n🔥 BEST TRADEOFF (λ = {LAMBDA}):")
    print(df.sort_values(by="tradeoff_score", ascending=False).head(5))

    # ── Variance check (VERY IMPORTANT for your research) ─
    print("\n🧠 VARIANCE DIAGNOSIS:")
    for col in ["accuracy_pct", "full_model_pct", "avg_confidence", "avg_dynamic_threshold"]:
        if col in df.columns:
            print(f"{col}: std={df[col].std():.3f}, range={(df[col].max()-df[col].min()):.3f}")


def save_table(df):
    output_path = RESULTS_DIR / "combined_results.csv"
    df.to_csv(output_path, index=False)
    print(f"\n💾 Saved combined table → {output_path}")


def main():
    df = load_all_summaries(RESULTS_DIR)

    if df.empty:
        print("❌ No summary files found!")
        return

    analyze(df)
    save_table(df)

    print("\n✅ Done! Open CSV in Excel / Pandas for plots.")


if __name__ == "__main__":
    main()