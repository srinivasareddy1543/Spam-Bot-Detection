import os
import json
import logging
from catboost import CatBoostClassifier

logger = logging.getLogger(__name__)

class ModelIO:
    @staticmethod
    def save_model(model: CatBoostClassifier, features: list, params: dict, metrics: dict, output_dir: str, prefix: str = "best_model"):
        os.makedirs(output_dir, exist_ok=True)
        
        # Save model
        model_path = os.path.join(output_dir, f"{prefix}.cbm")
        model.save_model(model_path)
        
        # Save metadata
        metadata = {
            "features": features,
            "params": params,
            "metrics": metrics
        }
        meta_path = os.path.join(output_dir, f"{prefix}_metadata.json")
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=4)
            
        logger.info(f"Model and metadata saved to {output_dir}")

    @staticmethod
    def load_model(output_dir: str, prefix: str = "best_model") -> tuple:
        model_path = os.path.join(output_dir, f"{prefix}.cbm")
        meta_path = os.path.join(output_dir, f"{prefix}_metadata.json")
        
        if not os.path.exists(model_path) or not os.path.exists(meta_path):
            logger.error("Model or metadata not found.")
            return None, None
            
        model = CatBoostClassifier()
        model.load_model(model_path)
        
        with open(meta_path, "r") as f:
            metadata = json.load(f)
            
        return model, metadata
