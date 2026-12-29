import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class CatBoostInferrer:
    def __init__(self, model):
        self.model = model
        
    def predict(self, df: pd.DataFrame, feature_names: list) -> pd.DataFrame:
        logger.info("Making inference...")
        
        # Ensure only the trained features are passed, in the correct order
        missing = [f for f in feature_names if f not in df.columns]
        if missing:
            logger.warning(f"Missing features in inference data, filling with 0: {missing}")
            for m in missing:
                df[m] = 0
                
        X = df[feature_names]
        
        preds = self.model.predict(X).flatten()
        probas = self.model.predict_proba(X)
        
        results = pd.DataFrame({
            'prediction_code': preds,
            'confidence': np.max(probas, axis=1)
        })
        
        # Add class probabilities if needed
        for i in range(probas.shape[1]):
            results[f'class_{i}_prob'] = probas[:, i]
            
        return results
