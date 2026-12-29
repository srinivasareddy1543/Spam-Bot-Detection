import os
import logging

logger = logging.getLogger(__name__)

class ModelLoader:
    _instance = None
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
        
    def __init__(self):
        logger.info("Initializing ModelLoader singleton...")
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        
        # Load CatBoost Model once
        from catboost import CatBoostClassifier
        self.catboost_model = CatBoostClassifier()
        cb_path = os.path.join(self.base_dir, 'models', 'catboost_model', 'checkpoints', 'best_model.cbm')
        if os.path.exists(cb_path):
            self.catboost_model.load_model(cb_path)
            logger.info("CatBoost model loaded in memory.")
        else:
            logger.warning(f"CatBoost model not found at {cb_path}")
            
        # In a real environment, load BERT pipeline here
        # self.bert_model = ...
        
        # Load XAI Explainer singleton
        from models.xai.shap_explainer import SHAPExplainer
        from models.xai.ensemble_explainer import EnsembleExplainer
        
        # Prevent re-loading inside XAI by reusing the already loaded catboost_model
        self.shap_explainer = SHAPExplainer(self.base_dir) 
        self.ensemble_explainer = EnsembleExplainer(self.base_dir)
        logger.info("XAI components loaded.")
