import os
import json
import logging
import numpy as np

logger = logging.getLogger(__name__)

class EnsembleExplainer:
    def __init__(self, base_dir: str):
        self.weights_path = os.path.join(base_dir, 'models', 'ensemble_model', 'checkpoints', 'ensemble_weights.npy')
        
    def get_contributions(self, cb_probas, bert_probas, gnn_probas, final_pred_idx):
        if not os.path.exists(self.weights_path):
            weights = np.array([0.70, 0.20, 0.10])
        else:
            weights = np.load(self.weights_path)
            
        # Calculate how much probability mass each model contributed to the WINNING class
        cb_contrib = weights[0] * cb_probas[final_pred_idx]
        bert_contrib = weights[1] * bert_probas[final_pred_idx]
        gnn_contrib = weights[2] * gnn_probas[final_pred_idx]
        
        total = cb_contrib + bert_contrib + gnn_contrib + 1e-9
        
        return {
            "behavioral_catboost_pct": round((cb_contrib / total) * 100, 1),
            "semantic_bert_pct": round((bert_contrib / total) * 100, 1),
            "structural_gnn_pct": round((gnn_contrib / total) * 100, 1)
        }
