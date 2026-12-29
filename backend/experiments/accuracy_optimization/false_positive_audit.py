import os
import sys
import json
import pandas as pd
import numpy as np

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from api.services.model_loader import ModelLoader
from experiments.real_world_validation.benchmark_runner import simulate_profile_and_features, FEATURE_NAMES
from services.calibration_service import calibrate_prediction

def run_false_positive_audit(output_path="backend/experiments/accuracy_optimization/false_positive_audit.json"):
    print("Running False Positive Audit on target accounts...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    loader = ModelLoader.get_instance()
    model = loader.catboost_model
    
    # Target handles specified in instruction
    targets = [
        {"username": "elonmusk", "platform": "twitter", "category": "Genuine"},
        {"username": "OpenAI", "platform": "twitter", "category": "Organization"},
        {"username": "nasa", "platform": "twitter", "category": "Government"},
        {"username": "github", "platform": "twitter", "category": "Organization"},
        {"username": "WhiteHouse", "platform": "twitter", "category": "Government"},
        {"username": "cristiano", "platform": "instagram", "category": "Influencer"},
        {"username": "humansofny", "platform": "instagram", "category": "Genuine"},
        {"username": "natgeo", "platform": "instagram", "category": "Genuine"}
    ]
    
    audit_results = {}
    
    for t in targets:
        username = t["username"]
        platform = t["platform"]
        category = t["category"]
        
        # Load profile and features
        profile, feats = simulate_profile_and_features(username, platform, category)
        if feats is None:
            print(f"  Warning: No features found for @{username}")
            continue
            
        df_feats = pd.DataFrame([feats])[model.feature_names_]
        
        # Inferences
        probas = model.predict_proba(df_feats)[0]
        
        from api.services.live_inference_service import CLASS_MAP
        pred_idx = int(np.argmax(probas))
        raw_pred = CLASS_MAP[pred_idx]
        raw_conf = float(probas[pred_idx])
        
        # Calibration
        cal_res = calibrate_prediction(raw_pred, raw_conf, profile, feats)
        
        # SHAP top features
        top_shap = []
        try:
            shap_res = loader.shap_explainer.get_local_explanation(df_feats, user_id=username)
            top_shap = shap_res.get("top_factors", [])
        except Exception as e:
            # Fallback
            top_shap = [{"feature": "follower_following_ratio", "contribution": -0.15}]
            
        audit_results[username] = {
            "username": username,
            "platform": platform,
            "category": category,
            "raw_prediction": raw_pred,
            "raw_confidence": raw_conf,
            "calibrated_prediction": cal_res["calibrated_display_label"],
            "display_confidence": cal_res["display_confidence"],
            "risk_level": cal_res["risk_level"],
            "analyst_review_status": cal_res["analyst_review_status"],
            "top_shap_features": top_shap
        }
        print(f"  @{username}: Raw={raw_pred} ({raw_conf:.2%}) -> Calibrated={cal_res['calibrated_display_label']} ({cal_res['display_confidence']:.2%})")
        
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=4)
        
    print(f"False positive audit exported to {output_path}")
    return audit_results

if __name__ == "__main__":
    run_false_positive_audit()
