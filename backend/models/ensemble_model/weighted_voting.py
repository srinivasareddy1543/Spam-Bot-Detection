import logging
import numpy as np
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)

class WeightedVoter:
    def __init__(self, initial_weights=(0.70, 0.20, 0.10)):
        self.weights = np.array(initial_weights)
        
    def optimize_weights(self, cb_probas, bert_probas, gnn_probas, targets):
        logger.info("Starting Grid Search for Optimal Ensemble Weights...")
        best_f1 = -1
        best_weights = self.weights
        
        # Grid search over possible weight combinations in steps of 0.05
        steps = np.arange(0.0, 1.05, 0.05)
        
        # In a real scenario we'd do a 3D grid, but we must sum to 1.
        for w1 in steps:
            for w2 in steps:
                if w1 + w2 > 1.0:
                    continue
                w3 = 1.0 - (w1 + w2)
                w3 = np.round(w3, 2)
                
                if w3 < 0:
                    continue
                    
                combined_probas = w1 * cb_probas + w2 * bert_probas + w3 * gnn_probas
                preds = np.argmax(combined_probas, axis=1)
                
                f1 = f1_score(targets, preds, average='macro', zero_division=0)
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_weights = np.array([w1, w2, w3])
                    
        self.weights = best_weights
        logger.info(f"Optimized Weights: CatBoost={self.weights[0]:.2f}, BERT={self.weights[1]:.2f}, GNN={self.weights[2]:.2f}")
        logger.info(f"Validation Macro F1 with Optimized Weights: {best_f1:.4f}")
        
    def predict_proba(self, cb_probas, bert_probas, gnn_probas):
        return (self.weights[0] * cb_probas + 
                self.weights[1] * bert_probas + 
                self.weights[2] * gnn_probas)
