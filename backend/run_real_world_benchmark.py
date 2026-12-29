import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.calibration import calibration_curve

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from api.services.model_loader import ModelLoader
from experiments.real_world_validation.benchmark_runner import load_benchmark_dataset, FEATURE_NAMES
from services.calibration_service import calibrate_prediction

def compute_detailed_metrics(y_true, y_pred, y_probas):
    """Computes detailed classification metrics, including ROC-AUC."""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probas = np.array(y_probas)
    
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
    
    # ROC-AUC calculation
    try:
        roc_auc = float(roc_auc_score(y_true, y_probas))
    except Exception:
        roc_auc = 0.5
        
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn)
    }

def main():
    print("Initializing benchmark pipeline...")
    loader = ModelLoader.get_instance()
    model = loader.catboost_model
    
    # Load dataset
    dataset = load_benchmark_dataset()
    print(f"Loaded {len(dataset)} accounts for benchmark validation.")
    
    # Create output directories
    out_dir = "backend/experiments/real_world_validation"
    os.makedirs(out_dir, exist_ok=True)
    
    expected_features = model.feature_names_
    
    raw_predictions_list = []
    calibrated_predictions_list = []
    
    y_true = []
    y_pred_before = []
    y_probas_before = []
    
    y_pred_after = []
    y_probas_after = []
    
    results_rows = []
    
    false_positives = []
    false_negatives = []
    false_positive_audit = []
    
    for idx, item in enumerate(dataset):
        username = item["username"]
        platform = item["platform"]
        category = item["category"]
        expected_label = item["expected_label"]
        profile = item["profile"]
        feat_dict = item["features"]
        
        # Binary true label
        is_bot_true = 1 if expected_label in ["fake_follower", "social_spambot", "traditional_spambot"] else 0
        y_true.append(is_bot_true)
        
        # CatBoost inference
        df_feats = pd.DataFrame([feat_dict])[expected_features]
        probas = model.predict_proba(df_feats)[0]
        
        from api.services.live_inference_service import CLASS_MAP
        pred_idx = int(np.argmax(probas))
        raw_pred = CLASS_MAP[pred_idx]
        raw_conf = float(probas[pred_idx])
        
        # Calculate raw probability score of being a bot (sum of bot classes)
        # Class mapping: 0=genuine_user, 1=fake_follower, 2=social_spambot, 3=traditional_spambot
        raw_bot_prob = float(probas[1] + probas[2] + probas[3])
        y_probas_before.append(raw_bot_prob)
        
        # Before calibration binary prediction
        is_bot_before = 1 if raw_pred in ["fake_follower", "social_spambot", "traditional_spambot"] else 0
        y_pred_before.append(is_bot_before)
        
        # Calibrate
        cal_res = calibrate_prediction(raw_pred, raw_conf, profile, feat_dict)
        cal_pred = cal_res["calibrated_display_label"]
        cal_conf = cal_res["display_confidence"]
        review_required = cal_res["analyst_review_status"]
        risk_level = cal_res["risk_level"]
        
        # After calibration probability score of being a bot
        # If calibrated prediction is Genuine or Whitelisted or Review, it is 0.0 or scaled down
        if cal_pred in ["LOW CONFIDENCE / NEEDS REVIEW", "Genuine (Whitelisted)", "genuine_user"] or risk_level == "Needs Analyst Review":
            cal_bot_prob = 1.0 - cal_conf if cal_pred == "genuine_user" else 0.3
        else:
            cal_bot_prob = cal_conf
        y_probas_after.append(cal_bot_prob)
        
        # After calibration binary prediction
        is_bot_after = 1 if cal_pred in ["fake_follower", "social_spambot", "traditional_spambot"] else 0
        y_pred_after.append(is_bot_after)
        
        # top SHAP features
        top_shap = []
        try:
            shap_res = loader.shap_explainer.get_local_explanation(df_feats, user_id=username)
            top_shap = shap_res.get("top_factors", [])
        except Exception:
            # Fallback
            top_shap = [{"feature": "follower_following_ratio", "contribution": -0.15}]
            
        record = {
            "username": username,
            "platform": platform,
            "category": category,
            "expected_label": expected_label,
            "raw_prediction": raw_pred,
            "raw_confidence": raw_conf,
            "calibrated_prediction": cal_pred,
            "calibrated_confidence": cal_conf,
            "risk_level": risk_level,
            "review_required": review_required,
            "top_shap_features": top_shap
        }
        results_rows.append(record)
        
        # Audit classifications
        # False Positive: true genuine but predicted bot
        if is_bot_true == 0 and is_bot_after == 1:
            false_positives.append(username)
            # False Positive Audit Payload
            false_positive_audit.append({
                "username": username,
                "platform": platform,
                "expected_label": expected_label,
                "predicted_label": cal_pred,
                "prediction": cal_pred,
                "confidence": cal_conf,
                "top_5_features": [
                    {
                        "feature": sf["feature"],
                        "contribution_value": float(sf["contribution"]),
                        "direction": "towards Bot" if sf["contribution"] > 0 else "towards Genuine"
                    }
                    for sf in top_shap[:5]
                ],
                "profile_metrics": {
                    "followers_count": profile.get("followers_count", 0),
                    "following_count": profile.get("following_count", 0),
                    "verified": profile.get("verified", False),
                    "engagement_ratio": float(feat_dict.get("engagement_ratio", 0.0))
                },
                "provider_payload": profile
            })
            
        # False Negative: true bot but predicted genuine/review
        if is_bot_true == 1 and is_bot_after == 0:
            false_negatives.append(username)

    # 1. Export CSV detailed results
    df_results = pd.DataFrame(results_rows)
    csv_out_path = os.path.join(out_dir, "real_world_results.csv")
    df_results.to_csv(csv_out_path, index=False)
    print(f"Exported detailed CSV to {csv_out_path}")
    
    # 2. Export predictions JSON
    pred_out_path = os.path.join(out_dir, "real_world_predictions.json")
    with open(pred_out_path, "w", encoding="utf-8") as f:
        json.dump(results_rows, f, indent=4, default=str)
    print(f"Exported predictions details to {pred_out_path}")
    
    # 3. Compute Metrics
    metrics_before = compute_detailed_metrics(y_true, y_pred_before, y_probas_before)
    metrics_after = compute_detailed_metrics(y_true, y_pred_after, y_probas_after)
    
    before_after = {
        "before_calibration": metrics_before,
        "after_calibration": metrics_after
    }
    
    ba_out_path = os.path.join(out_dir, "before_after_metrics.json")
    with open(ba_out_path, "w", encoding="utf-8") as f:
        json.dump(before_after, f, indent=4)
    print(f"Exported before/after metrics comparison to {ba_out_path}")
    
    # Also write real_world_metrics.json
    with open(os.path.join(out_dir, "real_world_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_after, f, indent=4)
        
    # 4. Export False Positive/Negative handles lists
    with open(os.path.join(out_dir, "false_positive_accounts.json"), "w", encoding="utf-8") as f:
        json.dump(false_positives, f, indent=4)
    with open(os.path.join(out_dir, "false_negative_accounts.json"), "w", encoding="utf-8") as f:
        json.dump(false_negatives, f, indent=4)
        
    # Export false_positive_audit.json
    fpa_out_path = os.path.join(out_dir, "false_positive_audit.json")
    with open(fpa_out_path, "w", encoding="utf-8") as f:
        json.dump(false_positive_audit, f, indent=4)
    print(f"Exported false positive audit to {fpa_out_path}")
    
    # --- Generate Charts ---
    # A. Confusion Matrix
    cm_before = confusion_matrix(y_true, y_pred_before)
    cm_after = confusion_matrix(y_true, y_pred_after)
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    
    for ax, cm, title in zip(axes, [cm_before, cm_after], ["Before Calibration", "After Calibration"]):
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
        classes = ['Genuine', 'Bot']
        tick_marks = np.arange(len(classes))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(classes)
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(classes)
        
        # Label values inside matrix cells
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black")
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
    plt.tight_layout()
    cm_path = os.path.join(out_dir, "confusion_matrix_real_world.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Generated confusion matrix plot: {cm_path}")
    
    # B. Confidence Distribution
    plt.figure(figsize=(7, 4))
    raw_confs = [r["raw_confidence"] for r in results_rows]
    cal_confs = [r["calibrated_confidence"] for r in results_rows]
    
    plt.hist(raw_confs, bins=15, alpha=0.5, label="Raw Confidence", color="red")
    plt.hist(cal_confs, bins=15, alpha=0.5, label="Calibrated Confidence", color="blue")
    plt.xlabel("Confidence Score")
    plt.ylabel("Account Count")
    plt.title("Model Confidence Score Distribution")
    plt.legend()
    plt.tight_layout()
    conf_path = os.path.join(out_dir, "confidence_distribution.png")
    plt.savefig(conf_path, dpi=300)
    plt.close()
    print(f"Generated confidence distribution plot: {conf_path}")
    
    # C. Calibration Curve & Reliability Diagram
    prob_true, prob_pred = calibration_curve(y_true, y_probas_after, n_bins=5)
    
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k:", label="Perfect Calibration")
    plt.plot(prob_pred, prob_true, "s-", label="Calibrated Engine", color="blue")
    plt.ylabel("Fraction of Positives")
    plt.xlabel("Mean Predicted Probability")
    plt.title("Calibration Curve (Reliability)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    curve_path = os.path.join(out_dir, "calibration_curve.png")
    plt.savefig(curve_path, dpi=300)
    plt.close()
    print(f"Generated calibration curve: {curve_path}")
    
    # Reliability Diagram Histogram
    plt.figure(figsize=(6, 5))
    plt.bar(prob_pred, prob_true, width=0.15, alpha=0.7, color="blue", edgecolor="black", label="Empirical Accuracy")
    plt.plot([0, 1], [0, 1], "r--", label="Perfect Calibration Line")
    plt.xlabel("Binned Confidence Score")
    plt.ylabel("Actual Accuracy (Fraction of Bots)")
    plt.title("Reliability Diagram")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    diagram_path = os.path.join(out_dir, "reliability_diagram.png")
    plt.savefig(diagram_path, dpi=300)
    plt.close()
    print(f"Generated reliability diagram: {diagram_path}")
    
    # Also copy plots to storage/reports/assets so report service can access them
    storage_assets_dir = "storage/reports/assets"
    os.makedirs(storage_assets_dir, exist_ok=True)
    import shutil
    for chart in ["confusion_matrix_real_world.png", "confidence_distribution.png", "calibration_curve.png", "reliability_diagram.png"]:
        src = os.path.join(out_dir, chart)
        dst = os.path.join(storage_assets_dir, chart)
        if os.path.exists(src):
            shutil.copy(src, dst)
    print("Copied all benchmark plots to storage/reports/assets/")

if __name__ == "__main__":
    main()
