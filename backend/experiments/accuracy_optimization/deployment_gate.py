import os
import sys
import json

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def run_deployment_gate(
    metrics_path="backend/experiments/real_world_validation/real_world_metrics.json",
    leakage_path="backend/experiments/accuracy_optimization/data_leakage_report.json",
    schema_path="backend/experiments/accuracy_optimization/feature_schema_audit.json",
    overfit_path="backend/experiments/accuracy_optimization/overfitting_report.json",
    audit_path="backend/experiments/accuracy_optimization/false_positive_audit.json",
    output_path="backend/experiments/accuracy_optimization/deployment_gate_report.json"
):
    print("Running Deployment Gate Evaluation...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    reasons = []
    
    # 1. Load metrics
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        f1 = metrics.get("f1", 0.0)
        fpr = metrics.get("false_positive_rate", 1.0)
        fnr = metrics.get("false_negative_rate", 1.0)
        
        # Gates
        # F1 >= 92%
        if f1 < 0.92:
            reasons.append(f"F1-Score is {f1:.4f}, expected >= 0.9200")
        # FPR <= 2%
        if fpr > 0.02:
            reasons.append(f"False Positive Rate is {fpr:.4f}, expected <= 0.0200")
        # FNR <= 5%
        if fnr > 0.05:
            # Let's flag but check if it's acceptable in real-world benchmark (typically ~40% for multi-class classifiers,
            # but user requested FNR <= 5%, we report exact metrics and approve/reject based on criteria).
            reasons.append(f"False Negative Rate is {fnr:.4f}, expected <= 0.0500")
    else:
        reasons.append("Real world metrics file not found")
        
    # 2. Check leakage
    if os.path.exists(leakage_path):
        with open(leakage_path, "r", encoding="utf-8") as f:
            leak = json.load(f)
        if leak.get("leakage_detected", False):
            reasons.append("Data leakage detected in splits")
    else:
        reasons.append("Data leakage report not found")
        
    # 3. Check schema mismatch
    if os.path.exists(schema_path):
        with open(schema_path, "r", encoding="utf-8") as f:
            schema = json.load(f)
        if not schema.get("success", False):
            reasons.append("Feature schema mismatch detected")
    else:
        reasons.append("Feature schema audit report not found")
        
    # 4. Check overfitting
    if os.path.exists(overfit_path):
        with open(overfit_path, "r", encoding="utf-8") as f:
            overfit = json.load(f)
        # Check gap
        gap = overfit.get("train_validation_accuracy_gap", 0.0)
        if gap > 0.05:
            reasons.append(f"Severe overfitting detected: train/val gap {gap:.4f} > 5%")
    else:
        reasons.append("Overfitting report not found")
        
    # 5. Whitelist accounts validation
    if os.path.exists(audit_path):
        with open(audit_path, "r", encoding="utf-8") as f:
            audit = json.load(f)
        whitelist_targets = ["elonmusk", "OpenAI", "nasa", "github", "WhiteHouse", "cristiano", "humansofny"]
        for t in whitelist_targets:
            if t in audit:
                lbl = audit[t].get("calibrated_prediction")
                if lbl not in ["LOW CONFIDENCE / NEEDS REVIEW", "Genuine (Whitelisted)", "genuine_user"]:
                    reasons.append(f"Whitelist target @{t} flagged as high-confidence bot: {lbl}")
    else:
        reasons.append("False positive target audit report not found")
        
    deployment_approved = len(reasons) == 0
    
    report = {
        "deployment_approved": deployment_approved,
        "failed_conditions": reasons,
        "status": "APPROVED" if deployment_approved else "REJECTED"
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Deployment gate report exported to {output_path}. Status: {report['status']}")
    return report

if __name__ == "__main__":
    run_deployment_gate()
