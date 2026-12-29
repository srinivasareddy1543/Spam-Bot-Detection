import os
import sys
import logging
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.ensemble_model.data_loader import EnsembleDataLoader
from models.ensemble_model.weighted_voting import WeightedVoter
from models.ensemble_model.evaluate import EnsembleEvaluator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class EnsembleTrainer:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.reports_dir = os.path.join(base_dir, 'experiments', 'ensemble_reports')
        self.checkpoints_dir = os.path.join(base_dir, 'models', 'ensemble_model', 'checkpoints')
        self.loader = EnsembleDataLoader(base_dir)
        self.class_names = ['fake_follower', 'genuine_user', 'social_spambot', 'traditional_spambot']
        
    def run(self):
        logger.info("Initializing Ensemble Meta-Learner...")
        
        # Load validation data for weight optimization
        val_cb, val_bert, val_gnn, val_targets = self.loader.load_probas(split='val')
        
        if val_cb is None or val_targets is None:
            logger.error("Missing critical validation probability arrays. Aborting ensemble.")
            return
            
        if val_bert is None:
            logger.warning("BERT probabilities missing, backing off to zero-matrix.")
            val_bert = np.zeros_like(val_cb)
        elif val_bert.shape[1] < val_cb.shape[1]:
            logger.warning(f"BERT shape {val_bert.shape} mismatch with CB shape {val_cb.shape}. Padding missing 'social_spambot' class.")
            val_bert = np.insert(val_bert, 2, 0, axis=1)
            
        if val_gnn is None:
            logger.warning("GNN probabilities missing, backing off to zero-matrix.")
            val_gnn = np.zeros_like(val_cb)
            
        # Optimize Weights
        voter = WeightedVoter(initial_weights=(0.70, 0.20, 0.10))
        voter.optimize_weights(val_cb, val_bert, val_gnn, val_targets)
        
        # Load test data for final evaluation and ablations
        test_cb, test_bert, test_gnn, test_targets = self.loader.load_probas(split='test')
        if test_bert is None: 
            test_bert = np.zeros_like(test_cb)
        elif test_bert.shape[1] < test_cb.shape[1]:
            test_bert = np.insert(test_bert, 2, 0, axis=1)
            
        if test_gnn is None: 
            test_gnn = np.zeros_like(test_cb)
        
        logger.info("Running Ablation Experiments on Test Set...")
        
        # Ablation A: CatBoost Only
        logger.info("--- Ablation A: CatBoost Only ---")
        EnsembleEvaluator.evaluate(test_targets, test_cb, self.class_names, self.reports_dir, prefix='ablation_A_catboost')
        
        # Ablation B: CatBoost + BERT (Weight normalized)
        logger.info("--- Ablation B: CatBoost + BERT ---")
        w_cb = voter.weights[0] / (voter.weights[0] + voter.weights[1] + 1e-9)
        w_bert = voter.weights[1] / (voter.weights[0] + voter.weights[1] + 1e-9)
        cb_bert_probas = w_cb * test_cb + w_bert * test_bert
        EnsembleEvaluator.evaluate(test_targets, cb_bert_probas, self.class_names, self.reports_dir, prefix='ablation_B_cb_bert')
        
        # Ablation C: CatBoost + GNN (Weight normalized)
        logger.info("--- Ablation C: CatBoost + GNN ---")
        w_cb2 = voter.weights[0] / (voter.weights[0] + voter.weights[2] + 1e-9)
        w_gnn = voter.weights[2] / (voter.weights[0] + voter.weights[2] + 1e-9)
        cb_gnn_probas = w_cb2 * test_cb + w_gnn * test_gnn
        EnsembleEvaluator.evaluate(test_targets, cb_gnn_probas, self.class_names, self.reports_dir, prefix='ablation_C_cb_gnn')
        
        # Ablation D: Full Ensemble
        logger.info("--- Ablation D: Full Ensemble ---")
        full_probas = voter.predict_proba(test_cb, test_bert, test_gnn)
        metrics = EnsembleEvaluator.evaluate(test_targets, full_probas, self.class_names, self.reports_dir, prefix='ensemble_final')
        
        # Find Hardest Corrected Cases (Where CatBoost was wrong, but Ensemble was right)
        cb_preds = np.argmax(test_cb, axis=1)
        ens_preds = np.argmax(full_probas, axis=1)
        
        corrected_mask = (cb_preds != test_targets) & (ens_preds == test_targets)
        num_corrected = np.sum(corrected_mask)
        logger.info(f"Number of instances corrected by the Ensemble (CatBoost failed, Ensemble succeeded): {num_corrected}")
        
        if num_corrected > 0:
            corrected_indices = np.where(corrected_mask)[0][:10]
            logger.info("Sample corrected indices:")
            for idx in corrected_indices:
                logger.info(f"Idx: {idx} | True: {self.class_names[test_targets[idx]]} | "
                            f"CB Pred: {self.class_names[cb_preds[idx]]} | "
                            f"Ens Pred: {self.class_names[ens_preds[idx]]}")
                            
        # Save Weights
        logger.info("Saving optimized Ensemble weights...")
        np.save(os.path.join(self.checkpoints_dir, 'ensemble_weights.npy'), voter.weights)
        
        logger.info("Phase 8 Ensemble Pipeline Completed Successfully.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    trainer = EnsembleTrainer(base_dir)
    trainer.run()
