"""
inference.py  (Phase 3 — MLP Router Adaptive Inference)
--------------------------------------------------------------------------
Replaces rule-based hybrid routing with a learned MLPRouter that decides
whether to use early exit or full model per sample.

Decision logic:
    1. Always compute early exit logits (cheap forward pass)
    2. Extract features: confidence, entropy, margin
    3. Concatenate with controller state: accuracy_debt, energy_deficit
    4. Compute dynamic threshold from controller state
    5. MLPRouter predicts p_full
    6. if p_full > dynamic_threshold → full model (reason: "mlp_router_full")
       else                          → early exit  (reason: "mlp_router_early")
    7. Update Lyapunov controller with outcome

ENV overrides (used by run_experiments.py):
    STABLE_SLIM_SAMPLES   → NUM_SAMPLES    (int)
    STABLE_SLIM_OUT_DIR   → output dir     (str, default: "results")
    STABLE_SLIM_ROUTER    → router weights (str, default: "models/mlp_router.pth")
    STABLE_SLIM_THRESHOLD → p_full base cutoff  (float, default: 0.5)

Run from project root after training router:
    python inference.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

from backbone.mobilenet_with_exit import MobileNetWithExit
from controller.lyapunov_controller import LyapunovController
from router.mlp_router import MLPRouter
from router.inference import router_decide

import json
import csv
from datetime import datetime

# ── Config (all overridable via ENV) ───────────────────────────────────────
MODEL_PATH   = "models/model_path2/model.pth"
ROUTER_PATH  = "models/mlp_router.pth"
DATA_ROOT    = "dataset"
NUM_CLASSES  = 200
NUM_SAMPLES  = 50
ROUTER_THRESHOLD = 0.5          # base threshold; dynamic offset applied at runtime

# ── Dynamic threshold constants ────────────────────────────────────────────
# ── Dynamic threshold constants (ENV override enabled) ─────────────────────
alpha_env = os.getenv("STABLE_SLIM_ALPHA")
beta_env  = os.getenv("STABLE_SLIM_BETA")

ALPHA = float(alpha_env) if alpha_env is not None else 0.05
BETA  = float(beta_env)  if beta_env  is not None else 0.15
USE_DYNAMIC_THRESHOLD = os.getenv("STABLE_SLIM_DYNAMIC", "1") == "1"

THRESHOLD_MIN = 0.3
THRESHOLD_MAX = 0.8
ACCURACY_OVERRIDE_DEBT = 10.0

# ── Device ─────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Device] Using: {device}")


# ── Dynamic threshold ──────────────────────────────────────────────────────

def compute_dynamic_threshold(base_threshold: float,
                               energy_deficit: float,
                               accuracy_debt: float) -> (float, bool):
    """
    Adjust router threshold per-step based on live controller state.

    Fix 1 — Tuned scale:
        ALPHA=0.1, BETA=0.15 so the threshold meaningfully sweeps [0.3, 0.8]
        under normal Lyapunov controller operating ranges (~0–5).

    Fix 2 — sqrt non-linearity on energy:
        energy_push = ALPHA * sqrt(energy_deficit)
        Small deficit → gentle nudge. Large deficit → strong push toward early exit.
        Linear on accuracy_debt kept intentional: debt recovery should be proportional.

    Fix 3 — Accuracy override (hard floor):
        If accuracy_debt > ACCURACY_OVERRIDE_DEBT, bypass the formula entirely
        and return THRESHOLD_MIN (0.3). Forces the router into full-model mode
        until the controller recovers. override_fired=True is returned so callers
        can log and count override events.

    Returns:
        (threshold, override_fired)
    """
    # Fix 3: hard override — accuracy crisis, skip formula
    if accuracy_debt > ACCURACY_OVERRIDE_DEBT:
        return THRESHOLD_MIN, True

    # Fix 2: sqrt non-linearity on energy term
    energy_push   = ALPHA * np.sqrt(max(energy_deficit, 0.0))
    accuracy_pull = BETA  * accuracy_debt * 0.6

    threshold =   base_threshold + (energy_push * 0.8) - (accuracy_pull * 0.5)
    return float(np.clip(threshold, THRESHOLD_MIN, THRESHOLD_MAX)), False


# ── Model & data loading ───────────────────────────────────────────────────

def load_model():
    """Load trained backbone model weights from disk."""
    model = MobileNetWithExit(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    print(f"[Model] Loaded from '{MODEL_PATH}'")
    return model


def load_router():
    """Load trained MLPRouter weights from disk."""
    router = MLPRouter().to(device)
    router.load_state_dict(torch.load(ROUTER_PATH, map_location=device))
    router.eval()
    print(f"[Router] Loaded from '{ROUTER_PATH}'")
    return router


def load_val_dataset(data_root: str):
    """
    Load the validation set using ImageFolder.
    Samples are iterated one by one to simulate real-time edge inference.
    """
    val_transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std =[0.229, 0.224, 0.225]),
    ])
    return datasets.ImageFolder(
        root=f"{data_root}/val",
        transform=val_transform
    )


# ── Core inference loop ────────────────────────────────────────────────────

def run_inference(model, val_dataset, controller: LyapunovController,
                  router: MLPRouter, n: int):
    """
    Phase 3: MLP Router inference loop with dynamic threshold.

    Per-sample flow:
      1. Always compute early exit logits (cheap forward pass)
      2. Extract features: confidence, entropy, margin from early_logits
      3. Get controller state: accuracy_debt, energy_deficit
      4. Compute dynamic threshold from base + controller state
      5. MLPRouter predicts p_full from 5-dim feature vector
      6. if p_full > dyn_threshold → full model
         else                      → early exit
      7. Execute chosen path, get prediction
      8. Update controller with (correctness, used_full)
      9. Log per-step row + human-readable decision explanation
    """
    correct_total   = 0
    full_model_uses = 0
    conf_sum        = 0.0
    p_full_sum      = 0.0
    dyn_thresh_sum  = 0.0
    override_fires  = 0          # Fix 3: count accuracy override activations

    reason_counts = {"mlp_router_early": 0, "mlp_router_full": 0}
    per_step_log  = []

    # ── Tracking lists for evaluation metrics ──────────────────────────────
    latencies      = []
    confidences    = []
    p_fulls        = []
    dyn_thresholds = []

    # ── Table header ───────────────────────────────────────────────────────
    print("\n" + "="*125)
    print(f"{'Step':>4}  {'Conf':>6}  {'Entropy':>7}  {'Margin':>6}  "
          f"{'p_full':>6}  {'DynThr':>6}  {'OvrRd':>5}  {'Decision':>8}  {'Correct':>7}  "
          f"{'AccDebt':>8}  {'EnrgDef':>8}  {'Pred':>5}  {'True':>5}")
    print("="*125)

    for i in range(n):
        image, true_label = val_dataset[i]
        image = image.unsqueeze(0).to(device)   # (1, 3, 64, 64)

        # ── Latency timer starts here (wraps all inference logic) ──────────
        start_time = time.time()

        with torch.no_grad():

            # ── Step 1: Early exit forward pass (always computed) ──────────
            early_logits = model.forward_to_exit(image)           # (1, 200)

            # ── Step 2: Extract scalar features for logging ────────────────
            early_probs  = F.softmax(early_logits, dim=1)         # (1, C)
            confidence   = early_probs.max(dim=1).values.item()
            entropy      = -(early_probs * (early_probs + 1e-8).log()).sum(dim=1).item()
            top2         = early_probs.topk(2, dim=1).values
            margin       = (top2[:, 0] - top2[:, 1]).item()

            # ── Step 3: Get controller state ───────────────────────────────
            state = controller.get_state()

            # ── Step 4: Compute dynamic threshold ─────────────────────────
            # ── Step 4: Compute threshold (dynamic OR static) ─────────────

            if USE_DYNAMIC_THRESHOLD:
                dyn_threshold, override_fired = compute_dynamic_threshold(
                    base_threshold = ROUTER_THRESHOLD,
                    energy_deficit = state["energy_deficit"],
                    accuracy_debt  = state["accuracy_debt"],
                )
                if override_fired:
                    override_fires += 1
            else:
                # STATIC BASELINE (no adaptation)
                dyn_threshold = ROUTER_THRESHOLD
                override_fired = False
            

            # ── Step 5: MLPRouter decision (uses dynamic threshold) ────────
            decision, p_full = router_decide(
                early_logits   = early_logits,
                accuracy_debt  = state["accuracy_debt"],
                energy_deficit = state["energy_deficit"],
                router         = router,
                threshold      = dyn_threshold,
                device         = str(device),
            )

            # ── Step 6: Map decision to reason key & detail string ─────────
            if decision == "full":
                reason        = "mlp_router_full"
                ovr_tag       = " [OVERRIDE]" if override_fired else ""
                reason_detail = (
                    f"FULL{ovr_tag}   — p_full={p_full:.3f} > dyn_thresh={dyn_threshold:.3f}  "
                    f"conf={confidence:.3f}  margin={margin:.3f}  "
                    f"acc_debt={state['accuracy_debt']:.2f}  "
                    f"energy_def={state['energy_deficit']:.2f}"
                )
            else:
                reason        = "mlp_router_early"
                ovr_tag       = ""
                reason_detail = (
                    f"EARLY  — p_full={p_full:.3f} <= dyn_thresh={dyn_threshold:.3f}  "
                    f"conf={confidence:.3f}  margin={margin:.3f}  "
                    f"acc_debt={state['accuracy_debt']:.2f}  "
                    f"energy_def={state['energy_deficit']:.2f}"
                )

            reason_counts[reason] += 1

            # ── Step 7: Execute chosen path ────────────────────────────────
            if decision == "early":
                logits    = early_logits   # reuse already-computed (no extra cost)
                used_full = False
            else:
                logits    = model.forward_full(image)   # run remaining layers
                used_full = True
                full_model_uses += 1

            # ── Step 8: Prediction ─────────────────────────────────────────
            probs   = F.softmax(logits, dim=1)
            pred    = probs.argmax(dim=1).item()
            correct = (pred == true_label)
            if correct:
                correct_total += 1

        # ── Latency timer ends here ────────────────────────────────────────
        end_time = time.time()
        latencies.append(end_time - start_time)

        # ── Confidence, p_full, dyn_threshold tracking ─────────────────────
        confidences.append(confidence)
        p_fulls.append(p_full)
        dyn_thresholds.append(dyn_threshold)

        # ── Step 9: Update controller with outcome ─────────────────────────
        controller.update(correct=correct, used_full=used_full)
        updated_state = controller.get_state()

        # ── Accumulate running metrics ─────────────────────────────────────
        conf_sum        += confidence
        p_full_sum      += p_full
        dyn_thresh_sum  += dyn_threshold

        # ── Per-step table row ─────────────────────────────────────────────
        flag    = "✓" if correct else "✗"
        ovr_col = "YES" if override_fired else "   "
        print(f"{i+1:>4}  {confidence:>6.3f}  {entropy:>7.3f}  {margin:>6.3f}  "
              f"{p_full:>6.3f}  {dyn_threshold:>6.3f}  {ovr_col:>5}  {decision:>8}  {flag:>7}  "
              f"{updated_state['accuracy_debt']:>8.3f}  "
              f"{updated_state['energy_deficit']:>8.3f}  "
              f"{pred:>5}  {true_label:>5}")
        print(f"         → {reason_detail}")

        # ── Per-step record ────────────────────────────────────────────────
        per_step_log.append({
            "step"             : i + 1,
            "confidence"       : round(confidence, 6),
            "entropy"          : round(entropy, 6),
            "margin"           : round(margin, 6),
            "p_full"           : round(p_full, 6),
            "dyn_threshold"    : round(dyn_threshold, 6),
            "override_fired"   : bool(override_fired),
            "decision"         : decision,
            "reason"           : reason,
            "correct"          : bool(correct),
            "pred"             : int(pred),
            "true_label"       : int(true_label),
            "used_full_model"  : bool(used_full),
            "accuracy_debt"    : round(updated_state["accuracy_debt"], 6),
            "energy_deficit"   : round(updated_state["energy_deficit"], 6),
            "current_policy"   : updated_state["current_policy"],
            "latency_s"        : round(end_time - start_time, 6),
        })

    # ── Compute latency & distribution stats ───────────────────────────────
    lat_arr   = np.array(latencies)
    conf_arr  = np.array(confidences)
    pf_arr    = np.array(p_fulls)
    dt_arr    = np.array(dyn_thresholds)

    avg_latency       = float(lat_arr.mean())
    min_latency       = float(lat_arr.min())
    max_latency       = float(lat_arr.max())
    mean_conf         = float(conf_arr.mean())
    std_conf          = float(conf_arr.std())
    mean_p_full       = float(pf_arr.mean())
    std_p_full        = float(pf_arr.std())
    mean_dyn_thresh   = float(dt_arr.mean())
    std_dyn_thresh    = float(dt_arr.std())

    # ── Final summary ──────────────────────────────────────────────────────
    early_uses    = n - full_model_uses
    avg_conf      = conf_sum / n
    avg_p_full    = p_full_sum / n
    avg_dyn_thresh = dyn_thresh_sum / n
    final_state   = controller.get_state()

    print("="*125)
    print(f"\n{'─'*54} PHASE 3 SUMMARY {'─'*54}")
    print(f"  Samples evaluated        : {n}")
    print(f"  Accuracy                 : {100 * correct_total / n:.1f}%  "
          f"({correct_total}/{n} correct)")
    print(f"")
    print(f"  ── Routing breakdown ──────────────────────────────────────────────")
    print(f"  Early exit used          : {early_uses}/{n}  "
          f"({100 * early_uses / n:.1f}%)")
    print(f"  Full model used          : {full_model_uses}/{n}  "
          f"({100 * full_model_uses / n:.1f}%)")
    print(f"")
    print(f"  ── MLP Router decisions ───────────────────────────────────────────")
    print(f"  Routed → early exit      : {reason_counts['mlp_router_early']}/{n}  "
          f"({100 * reason_counts['mlp_router_early'] / n:.1f}%)")
    print(f"  Routed → full model      : {reason_counts['mlp_router_full']}/{n}  "
          f"({100 * reason_counts['mlp_router_full'] / n:.1f}%)")
    print(f"")
    print(f"  ── Dynamic threshold ──────────────────────────────────────────────")
    print(f"  Base threshold           : {ROUTER_THRESHOLD}")
    print(f"  Alpha (energy coeff)     : {ALPHA}  [sqrt non-linearity]")
    print(f"  Beta  (accuracy coeff)   : {BETA}  [linear]")
    print(f"  Clamp range              : [{THRESHOLD_MIN}, {THRESHOLD_MAX}]")
    print(f"  Accuracy override debt   : > {ACCURACY_OVERRIDE_DEBT}  → hard floor {THRESHOLD_MIN}")
    print(f"  Override fired           : {override_fires}/{n}  "
          f"({100 * override_fires / n:.1f}%)  "
          f"{'⚠ high — check model calibration' if override_fires / n > 0.2 else 'OK'}")
    print(f"  Dyn threshold mean ± std : {mean_dyn_thresh:.4f} ± {std_dyn_thresh:.4f}")
    print(f"  Dyn threshold min / max  : {dt_arr.min():.4f} / {dt_arr.max():.4f}")
    print(f"")
    print(f"  ── Router confidence ──────────────────────────────────────────────")
    print(f"  Avg softmax confidence   : {avg_conf:.4f}")
    print(f"  Avg p_full (router out)  : {avg_p_full:.4f}")
    print(f"")
    print(f"  ── Latency stats (seconds) ────────────────────────────────────────")
    print(f"  Avg latency              : {avg_latency:.6f}s")
    print(f"  Min latency              : {min_latency:.6f}s")
    print(f"  Max latency              : {max_latency:.6f}s")
    print(f"")
    print(f"  ── Confidence distribution ────────────────────────────────────────")
    print(f"  Confidence  mean ± std   : {mean_conf:.4f} ± {std_conf:.4f}")
    print(f"  p_full      mean ± std   : {mean_p_full:.4f} ± {std_p_full:.4f}")
    print(f"")
    print(f"  ── Final controller state ─────────────────────────────────────────")
    print(f"  Final acc debt           : {final_state['accuracy_debt']:.4f}")
    print(f"  Final energy deficit     : {final_state['energy_deficit']:.4f}")
    print(f"  Final policy             : {final_state['current_policy']}")
    print(f"{'─'*125}\n")

    # ── Build full results bundle ──────────────────────────────────────────
    summary = {
        "experiment_id"        : datetime.now().strftime("run_%Y%m%d_%H%M%S"),
        "timestamp"            : datetime.now().isoformat(),
        "phase"                : "phase3_mlp_router",
        "config": {
            "model_path"              : MODEL_PATH,
            "router_path"             : ROUTER_PATH,
            "num_classes"             : NUM_CLASSES,
            "num_samples"             : n,
            "base_threshold"          : ROUTER_THRESHOLD,
            "threshold_alpha"         : ALPHA if USE_DYNAMIC_THRESHOLD else None,
            "threshold_beta"          : BETA if USE_DYNAMIC_THRESHOLD else None,
            "threshold_min"           : THRESHOLD_MIN,
            "threshold_max"           : THRESHOLD_MAX,
            "accuracy_override_debt"  : ACCURACY_OVERRIDE_DEBT,
            "controller": {
                "cost_early"       : controller.cost_early,
                "cost_full"        : controller.cost_full,
                "accuracy_decay"   : controller.accuracy_decay,
                "energy_decay"     : controller.energy_decay,
                "accuracy_penalty" : controller.accuracy_penalty,
            },
        },
        "summary_metrics": {
            "accuracy_pct"                  : round(100 * correct_total / n, 4),
            "correct_count"                 : correct_total,
            "total_samples"                 : n,
            "early_exit_count"              : early_uses,
            "full_model_count"              : full_model_uses,
            "early_exit_pct"                : round(100 * early_uses / n, 4),
            "full_model_pct"                : round(100 * full_model_uses / n, 4),
            "routed_early_count"            : reason_counts["mlp_router_early"],
            "routed_full_count"             : reason_counts["mlp_router_full"],
            "routed_early_pct"              : round(100 * reason_counts["mlp_router_early"] / n, 4),
            "routed_full_pct"               : round(100 * reason_counts["mlp_router_full"] / n, 4),
            "avg_confidence"                : round(avg_conf, 6),
            "avg_p_full"                    : round(avg_p_full, 6),
            "avg_dyn_threshold"             : round(avg_dyn_thresh, 6),
            "mean_dyn_threshold"            : round(mean_dyn_thresh, 6),
            "std_dyn_threshold"             : round(std_dyn_thresh, 6),
            "min_dyn_threshold"             : round(float(dt_arr.min()), 6),
            "max_dyn_threshold"             : round(float(dt_arr.max()), 6),
            "override_fire_count"           : override_fires,
            "override_fire_pct"             : round(100 * override_fires / n, 4),
            "avg_latency_s"                 : round(avg_latency, 6),
            "min_latency_s"                 : round(min_latency, 6),
            "max_latency_s"                 : round(max_latency, 6),
            "mean_confidence"               : round(mean_conf, 6),
            "std_confidence"                : round(std_conf, 6),
            "mean_p_full"                   : round(mean_p_full, 6),
            "std_p_full"                    : round(std_p_full, 6),
            "final_accuracy_debt"           : round(final_state["accuracy_debt"], 6),
            "final_energy_deficit"          : round(final_state["energy_deficit"], 6),
            "final_policy"                  : final_state["current_policy"],
        },
        "per_step_log": per_step_log,
    }

    return summary


# ── Save helpers ───────────────────────────────────────────────────────────

def save_results(summary: dict, out_dir: str = "results"):
    """
    Saves all inference results into `out_dir/` folder:

        results/
        ├── run_YYYYMMDD_HHMMSS_full.json    ← complete record (config + summary + log)
        ├── run_YYYYMMDD_HHMMSS_summary.json ← summary metrics only (quick comparison)
        ├── run_YYYYMMDD_HHMMSS_steps.csv    ← per-step log as CSV (pandas / Excel)
        └── phase3_results.csv               ← append-mode aggregate across runs
    """
    os.makedirs(out_dir, exist_ok=True)
    run_id  = summary["experiment_id"]
    metrics = summary["summary_metrics"]

    # 1. Full JSON ──────────────────────────────────────────────────────────
    full_json_path = os.path.join(out_dir, f"{run_id}_full.json")
    with open(full_json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Saved] Full results  → {full_json_path}")

    # 2. Summary-only JSON ─────────────────────────────────────────────────
    summary_only = {
        "experiment_id"  : summary["experiment_id"],
        "timestamp"      : summary["timestamp"],
        "phase"          : summary["phase"],
        "config"         : summary["config"],
        "summary_metrics": metrics,
    }
    summary_json_path = os.path.join(out_dir, f"{run_id}_summary.json")
    with open(summary_json_path, "w") as f:
        json.dump(summary_only, f, indent=2)
    print(f"[Saved] Summary only  → {summary_json_path}")

    # 3. Per-step CSV ──────────────────────────────────────────────────────
    csv_path = os.path.join(out_dir, f"{run_id}_steps.csv")
    if summary["per_step_log"]:
        fieldnames = list(summary["per_step_log"][0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary["per_step_log"])
        print(f"[Saved] Per-step CSV  → {csv_path}")

    # 4. Aggregate phase3_results.csv (append mode) ────────────────────────
    agg_csv_path = os.path.join(out_dir, "phase3_theshold_result_with_increaced__sample_size.csv")
    agg_fieldnames = [
        "experiment_id",
        "timestamp",
        "base_threshold",
        "accuracy",
        "avg_latency",
        "early_exit_ratio",
        "full_model_ratio",
        "mean_conf",
        "mean_p_full",
        "mean_dyn_threshold",
        "std_dyn_threshold",
        "override_fire_pct",
    ]
    agg_row = {
        "experiment_id"      : run_id,
        "timestamp"          : summary["timestamp"],
        "base_threshold"     : summary["config"]["base_threshold"],
        "accuracy"           : metrics["accuracy_pct"],
        "avg_latency"        : metrics["avg_latency_s"],
        "early_exit_ratio"   : round(metrics["early_exit_pct"] / 100, 6),
        "full_model_ratio"   : round(metrics["full_model_pct"] / 100, 6),
        "mean_conf"          : metrics["mean_confidence"],
        "mean_p_full"        : metrics["mean_p_full"],
        "mean_dyn_threshold" : metrics["mean_dyn_threshold"],
        "std_dyn_threshold"  : metrics["std_dyn_threshold"],
        "override_fire_pct"  : metrics["override_fire_pct"],
    }

    write_header = not os.path.exists(agg_csv_path)
    with open(agg_csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=agg_fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(agg_row)
    print(f"[Saved] Aggregate CSV → {agg_csv_path}  (appended run: {run_id})")

    print(f"\n[Results] All files saved under '{out_dir}/' with run ID: {run_id}\n")


# ── Entry point ────────────────────────────────────────────────────────────

def main():
    global NUM_SAMPLES, ROUTER_PATH, ROUTER_THRESHOLD

    # ── ENV overrides ──────────────────────────────────────────────────────
    if os.getenv("STABLE_SLIM_SAMPLES"):
        NUM_SAMPLES = int(os.getenv("STABLE_SLIM_SAMPLES"))

    if os.getenv("STABLE_SLIM_ROUTER"):
        ROUTER_PATH = os.getenv("STABLE_SLIM_ROUTER")

    if os.getenv("STABLE_SLIM_THRESHOLD"):
        ROUTER_THRESHOLD = float(os.getenv("STABLE_SLIM_THRESHOLD"))

    out_dir = os.getenv("STABLE_SLIM_OUT_DIR", "results")

    # ── Print active config ────────────────────────────────────────────────
    mode = "DYNAMIC" if USE_DYNAMIC_THRESHOLD else "STATIC"

    print(f"[Config] ROUTER={ROUTER_PATH}  BASE_THRESHOLD={ROUTER_THRESHOLD}  "
        f"SAMPLES={NUM_SAMPLES}  OUT='{out_dir}'")

    if USE_DYNAMIC_THRESHOLD:
        print(f"[Router] Mode: {mode} | alpha={ALPHA} beta={BETA} "
            f"| clamp=[{THRESHOLD_MIN},{THRESHOLD_MAX}]")
    else:
        print(f"[Router] Mode: {mode} | threshold={ROUTER_THRESHOLD} (fixed)")
    
    

    model       = load_model()
    router      = load_router()
    val_dataset = load_val_dataset(DATA_ROOT)

    controller = LyapunovController(
        cost_early       = 0.3,
        cost_full        = 1.0,
        accuracy_decay   = 0.95,
        energy_decay     = 0.95,
        accuracy_penalty = 0.5,
    )

    print(f"[Controller] Initial state : {controller.get_state()}")
    print(f"[Router]     Base threshold: {ROUTER_THRESHOLD}  "
          f"(dynamic, alpha={ALPHA}, beta={BETA})")

    summary = run_inference(model, val_dataset, controller, router, n=NUM_SAMPLES)
    save_results(summary, out_dir=out_dir)


if __name__ == "__main__":
    main()