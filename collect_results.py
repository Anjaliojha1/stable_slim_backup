import os
import json
import csv

RESULTS_DIR = "results"
OUTPUT_FILE = os.path.join(RESULTS_DIR, "final_threshold_comparison.csv")


def extract_threshold(config):
    """Safely extract threshold from config."""
    return config.get("router_threshold", None)


def main():
    rows = []

    for file in os.listdir(RESULTS_DIR):
        if file.endswith("_summary.json"):
            path = os.path.join(RESULTS_DIR, file)

            with open(path, "r") as f:
                data = json.load(f)

            metrics = data.get("summary_metrics", {})
            config = data.get("config", {})

            row = {
                "file": file,
                "threshold": extract_threshold(config),
                "accuracy_pct": metrics.get("accuracy_pct"),
                "early_exit_pct": metrics.get("early_exit_pct"),
                "full_model_pct": metrics.get("full_model_pct"),
                "avg_confidence": metrics.get("avg_confidence"),
                "avg_p_full": metrics.get("avg_p_full"),
                "final_accuracy_debt": metrics.get("final_accuracy_debt"),
                "final_energy_deficit": metrics.get("final_energy_deficit"),
            }

            rows.append(row)

    # Sort by threshold (important for analysis)
    rows = sorted(rows, key=lambda x: (x["threshold"] if x["threshold"] is not None else 0))

    # Write CSV
    if rows:
        fieldnames = rows[0].keys()

        with open(OUTPUT_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"\n✅ Final comparison saved to: {OUTPUT_FILE}")
    else:
        print("⚠️ No summary files found in results/")


if __name__ == "__main__":
    main()