import os
import sys
import json
import numpy as np
import pandas as pd

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from api.services.model_loader import ModelLoader
from experiments.real_world_validation.benchmark_runner import load_benchmark_dataset, FEATURE_NAMES
from services.calibration_service import calibrate_prediction

def compute_binary_metrics(y_true, y_pred):
    """Computes binary classification metrics."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    
    total = len(y_true)
    accuracy = float((tp + tn) / total) if total > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn)
    }

def run_calibration_with_threshold(prediction, confidence, profile, feature_row, threshold):
    """Custom calibration call substituting the test threshold."""
    # We implement the same rules but with parameterizable threshold
    raw_prediction = prediction
    raw_confidence = confidence

    display_confidence = raw_confidence
    calibrated_display_label = raw_prediction
    analyst_review_status = False
    
    username = str(profile.get("username", "")).lower().lstrip("@").strip()
    verified = bool(profile.get("verified", False))
    followers = int(profile.get("followers_count", 0) or 0)
    engagement_ratio = float(feature_row.get("engagement_ratio", 0.0))
    
    category = str(profile.get("category", "")).lower()
    is_org = "org" in category or "business" in category or "brand" in category or any(kw in username for kw in ["openai", "google", "microsoft", "github", "nasa", "who"])
    is_gov = "gov" in category or "official" in category or any(kw in username for kw in ["whitehouse", "cdcgov", "isro", "nasa"])
    
    is_bot = raw_prediction != "genuine_user"

    # Whitelist
    from services.calibration_service import TRUSTED_ACCOUNTS

    # Rule 3: High Follower & Engagement
    if followers > 100000 and engagement_ratio > 0.005 and is_bot:
        display_confidence = display_confidence * 0.70

    # Rule 4: Org / Gov / Verified Dampening
    if (is_org or is_gov or verified) and is_bot:
        display_confidence = display_confidence * 0.75

    # Rule 1: Confidence Threshold
    if display_confidence < threshold:
        calibrated_display_label = "LOW CONFIDENCE / NEEDS REVIEW"
        analyst_review_status = True

    # Rule 2: Verified under threshold + 0.15
    risk_level_str = None
    if verified and display_confidence < (threshold + 0.15):
        risk_level_str = "Needs Analyst Review"
        analyst_review_status = True
        
    # Rule 5: Whitelist
    if username in TRUSTED_ACCOUNTS:
        analyst_review_status = True
        if display_confidence >= threshold:
            calibrated_display_label = "Genuine (Whitelisted)"
        else:
            calibrated_display_label = "LOW CONFIDENCE / NEEDS REVIEW"
        risk_level_str = "Low Risk — Genuine Account"

    return {
        "calibrated_display_label": calibrated_display_label,
        "display_confidence": display_confidence,
        "analyst_review_status": analyst_review_status
    }

def main():
    print("Loading model and benchmark dataset...")
    loader = ModelLoader.get_instance()
    model = loader.catboost_model
    
    dataset = load_benchmark_dataset()
    print(f"Loaded {len(dataset)} accounts for optimization.")
    
    # 1. Run raw inference on all accounts first
    raw_inferences = []
    y_true = []
    
    # Prepare Pool columns
    expected_features = model.feature_names_
    
    for item in dataset:
        feat_dict = item["features"]
        df_feats = pd.DataFrame([feat_dict])[expected_features]
        
        # predict probabilities
        probas = model.predict_proba(df_feats)[0]
        
        from api.services.live_inference_service import CLASS_MAP
        pred_idx = int(np.argmax(probas))
        prediction = CLASS_MAP[pred_idx]
        confidence = float(probas[pred_idx])
        
        raw_inferences.append({
            "prediction": prediction,
            "confidence": confidence,
            "profile": item["profile"],
            "features": feat_dict
        })
        
        # True label: 1 if expected is a bot else 0
        expected = item["expected_label"]
        y_true.append(1 if expected in ["fake_follower", "social_spambot", "traditional_spambot"] else 0)

    # Calculate BEFORE calibration metrics
    y_pred_before = []
    for inf in raw_inferences:
        raw_pred = inf["prediction"]
        y_pred_before.append(1 if raw_pred in ["fake_follower", "social_spambot", "traditional_spambot"] else 0)
    
    before_metrics = compute_binary_metrics(y_true, y_pred_before)
    print("\n--- Metrics BEFORE Calibration ---")
    print(f"Accuracy:  {before_metrics['accuracy']:.4f}")
    print(f"Precision: {before_metrics['precision']:.4f}")
    print(f"Recall:    {before_metrics['recall']:.4f}")
    print(f"F1:        {before_metrics['f1']:.4f}")
    print(f"FPR:       {before_metrics['false_positive_rate']:.4f}")
    print(f"FNR:       {before_metrics['false_negative_rate']:.4f}")

    # 2. Test candidate thresholds
    thresholds = [0.50, 0.55, 0.60, 0.65, 0.70]
    candidate_results = {}
    
    for t in thresholds:
        y_pred_after = []
        for inf in raw_inferences:
            cal_res = run_calibration_with_threshold(
                inf["prediction"], inf["confidence"], inf["profile"], inf["features"], t
            )
            lbl = cal_res["calibrated_display_label"]
            # Any bot label with high confidence is Positive, everything else (LOW CONFIDENCE, Genuine) is Negative
            y_pred_after.append(1 if lbl in ["fake_follower", "social_spambot", "traditional_spambot"] else 0)
            
        metrics = compute_binary_metrics(y_true, y_pred_after)
        candidate_results[t] = metrics
        print(f"\n--- Metrics with Threshold {t:.2f} ---")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1:        {metrics['f1']:.4f}")
        print(f"FPR:       {metrics['false_positive_rate']:.4f}")
        print(f"FNR:       {metrics['false_negative_rate']:.4f}")

    # 3. Select best threshold
    # Rule: Minimize FPR first. Tie-breaker: Maximize F1.
    best_t = None
    best_fpr = 1.0
    best_f1 = 0.0
    
    for t, met in candidate_results.items():
        fpr = met["false_positive_rate"]
        f1 = met["f1"]
        if fpr < best_fpr:
            best_fpr = fpr
            best_f1 = f1
            best_t = t
        elif fpr == best_fpr:
            if f1 > best_f1:
                best_f1 = f1
                best_t = t
                
    print(f"\n>>> Selected Best Threshold: {best_t} (FPR={best_fpr:.4f}, F1={best_f1:.4f})")
    
    output = {
        "best_threshold": float(best_t),
        "minimizing_fpr": float(best_fpr),
        "matching_f1": float(best_f1),
        "before_calibration_metrics": before_metrics,
        "after_calibration_metrics": candidate_results[best_t],
        "candidate_threshold_metrics": {str(t): m for t, m in candidate_results.items()}
    }
    
    out_dir = "backend/experiments/real_world_validation"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "best_threshold.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)
    print(f"Exported best threshold configurations to {out_path}")

if __name__ == "__main__":
    main()
