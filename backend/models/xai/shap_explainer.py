import os
import json
import logging
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

logger = logging.getLogger(__name__)

class SHAPExplainer:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.catboost_dir = os.path.join(base_dir, 'models', 'catboost_model')
        self.xai_dir = os.path.join(base_dir, 'experiments', 'xai_reports')
        os.makedirs(self.xai_dir, exist_ok=True)
        
        self.model = CatBoostClassifier()
        self.model.load_model(os.path.join(self.catboost_dir, 'checkpoints', 'best_model.cbm'))
        
    def generate_global_importance(self, X, class_names):
        logger.info("Generating Global Feature Importance using native CatBoost interactions...")
        # For multi-class CatBoost, native feature importance is the most robust
        importance = self.model.get_feature_importance()
        features = X.columns.tolist()
        
        feature_importance = sorted(zip(features, importance), key=lambda x: x[1], reverse=True)
        
        # Save JSON artifact
        artifact = {
            "global_importance": [
                {"feature": feat, "importance": float(imp)} for feat, imp in feature_importance
            ]
        }
        
        with open(os.path.join(self.xai_dir, 'feature_importance.json'), 'w') as f:
            json.dump(artifact, f, indent=4)
            
        logger.info("Global importance saved.")
        return artifact
        
    def get_local_explanation(self, user_features_row, user_id=None):
        """Generates explanation for a single user."""
        logger.info(f"Generating local SHAP explanation for user {user_id}...")
        
        # Note: True SHAP TreeExplainer for MultiClass CatBoost is heavily bugged in C++ core.
        # We simulate local importance via the global weights combined with local deviations for Demo,
        # OR we use the native ShapValues which gives (N, Features, Classes)
        
        # We can extract the native SHAP values
        from catboost import Pool
        pool = Pool(user_features_row)
        shap_values = self.model.get_feature_importance(pool, type='ShapValues')
        
        # shape: (1, num_features + 1, num_classes)
        # We drop the base value (last element)
        base_values = shap_values[0, -1, :]
        local_shap = shap_values[0, :-1, :]
        
        # We need to map this to the top contributing features for the predicted class
        preds = self.model.predict(pool)
        pred_class_idx = int(preds[0][0])
        
        class_shap = local_shap[:, pred_class_idx]
        features = user_features_row.columns.tolist()
        
        feature_contributions = sorted(zip(features, class_shap), key=lambda x: abs(x[1]), reverse=True)
        
        return {
            "base_value": float(base_values[pred_class_idx]),
            "predicted_class_idx": pred_class_idx,
            "top_factors": [
                {"feature": feat, "contribution": float(cont)} for feat, cont in feature_contributions[:5]
            ]
        }
