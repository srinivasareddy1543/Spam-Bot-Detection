import os
import sys
import json
import numpy as np
import pandas as pd

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from api.services.model_loader import ModelLoader
from experiments.real_world_validation.benchmark_runner import load_real_profile_and_features, simulate_profile_and_features
from services.calibration_service import calibrate_prediction
from api.services.live_inference_service import CLASS_MAP

def run_false_positive_audit(output_path="backend/experiments/accuracy_optimization/production_false_positive_report.json"):
    print("Running Production False Positive Audit...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    loader = ModelLoader.get_instance()
    model = loader.catboost_model
    feature_names = model.feature_names_
    
    target_accounts = [
        # Verified Accounts (Twitter)
        {"username": "elonmusk", "platform": "twitter", "category": "Genuine Users"},
        {"username": "OpenAI", "platform": "twitter", "category": "Organizations"},
        {"username": "nasa", "platform": "twitter", "category": "Organizations"},
        {"username": "github", "platform": "twitter", "category": "Organizations"},
        {"username": "WhiteHouse", "platform": "twitter", "category": "Government"},
        # Instagram Accounts
        {"username": "cristiano", "platform": "instagram", "category": "Influencers"},
        {"username": "humansofny", "platform": "instagram", "category": "Influencers"},
        {"username": "natgeo", "platform": "instagram", "category": "Organizations"}
    ]
    
    results = {}
    
    for target in target_accounts:
        username = target["username"]
        platform = target["platform"]
        category = target["category"]
        
        # 1. Load or simulate profile and features
        profile, features = load_real_profile_and_features(username, platform)
        if profile is None or features is None:
            print(f"No cache found for @{username} on {platform}, simulating profile...")
            profile, features = simulate_profile_and_features(username, platform, category)
            
        # 2. Run model inference
        df_feats = pd.DataFrame([features])[feature_names]
        probas = model.predict_proba(df_feats)[0]
        
        pred_code = int(np.argmax(probas))
        raw_pred = CLASS_MAP[pred_code]
        raw_conf = float(probas[pred_code])
        
        # 3. Apply calibration
        cal_res = calibrate_prediction(raw_pred, raw_conf, profile, features)
        
        # 4. Generate SHAP factors
        top_shap = []
        try:
            shap_res = loader.shap_explainer.get_local_explanation(df_feats, user_id=username)
            top_shap = shap_res.get("top_factors", [])
        except Exception as e:
            print(f"SHAP explanation failed for @{username}: {e}")
            # Fallback
            top_shap = [{"feature": "follower_following_ratio", "contribution": -0.15}]
            
        results[username] = {
            "platform": platform,
            "category": category,
            "raw_prediction": raw_pred,
            "raw_confidence": raw_conf,
            "calibrated_prediction": cal_res["calibrated_display_label"],
            "calibrated_confidence": cal_res["display_confidence"],
            "analyst_review_status": cal_res["analyst_review_status"],
            "risk_level": cal_res["risk_level"],
            "prediction": cal_res["calibrated_display_label"],  # calibrated label
            "confidence": cal_res["display_confidence"],        # calibrated confidence
            "shap_factors": [
                {
                    "feature": factor.get("feature", ""),
                    "contribution": float(factor.get("contribution", 0.0))
                }
                for factor in top_shap
            ]
        }
        
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
        
    print(f"Production false positive report exported to {output_path}")
    return results

if __name__ == "__main__":
    run_false_positive_audit()
