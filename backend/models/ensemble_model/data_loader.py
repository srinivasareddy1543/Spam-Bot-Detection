import os
import numpy as np
import logging

logger = logging.getLogger(__name__)

class EnsembleDataLoader:
    def __init__(self, base_dir: str):
        self.catboost_dir = os.path.join(base_dir, 'models', 'catboost_model', 'predictions')
        self.bert_dir = os.path.join(base_dir, 'models', 'bert_model', 'predictions')
        self.gnn_dir = os.path.join(base_dir, 'models', 'gnn_model', 'predictions')
        
    def load_probas(self, split='val'):
        logger.info(f"Loading probability matrices for split: {split}")
        
        # Load CatBoost
        cb_path = os.path.join(self.catboost_dir, f"{split}_probas.npy")
        cb_probas = np.load(cb_path) if os.path.exists(cb_path) else None
        
        # Load BERT
        bert_path = os.path.join(self.bert_dir, f"{split}_bert_probas.npy")
        bert_probas = np.load(bert_path) if os.path.exists(bert_path) else None
        
        # Load GNN
        gnn_path = os.path.join(self.gnn_dir, f"{split}_gnn_probas.npy")
        gnn_probas = np.load(gnn_path) if os.path.exists(gnn_path) else None
        
        # Load Targets (Saved by CatBoost)
        targets_path = os.path.join(self.catboost_dir, f"{split}_targets.npy")
        targets = np.load(targets_path) if os.path.exists(targets_path) else None
        
        logger.info(f"Loaded - CatBoost: {cb_probas.shape if cb_probas is not None else 'None'}, "
                    f"BERT: {bert_probas.shape if bert_probas is not None else 'None'}, "
                    f"GNN: {gnn_probas.shape if gnn_probas is not None else 'None'}")
                    
        return cb_probas, bert_probas, gnn_probas, targets
