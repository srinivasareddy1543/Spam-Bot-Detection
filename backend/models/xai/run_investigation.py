import os
import sys
import json
import logging
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.xai.shap_explainer import SHAPExplainer
from models.xai.ensemble_explainer import EnsembleExplainer
from models.xai.explanation_formatter import ExplanationFormatter

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class XAIPipeline:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.xai_dir = os.path.join(base_dir, 'experiments', 'xai_reports')
        self.class_names = ['fake_follower', 'genuine_user', 'social_spambot', 'traditional_spambot']
        
        self.shap_explainer = SHAPExplainer(base_dir)
        self.ensemble_explainer = EnsembleExplainer(base_dir)
        
    def run_case_studies(self):
        logger.info("Initializing XAI Account Investigation Workflow...")
        
        # 1. Generate Global Interpretability
        users_df = pd.read_parquet(os.path.join(self.base_dir, 'datasets', 'features', 'master_feature_matrix.parquet'))
        users_df = users_df[users_df['account_type'] != 'unknown'].reset_index(drop=True)
        X = users_df.drop(columns=['user_id', 'account_type'])
        
        self.shap_explainer.generate_global_importance(X, self.class_names)
        
        # 2. Pick a few sample accounts for Deep Case Studies
        # To simulate the dashboard workflow, we select one of each class
        case_studies = []
        for c in self.class_names:
            sample_row = users_df[users_df['account_type'] == c].iloc[0]
            case_studies.append(sample_row)
            
        # Also grab the probabilities to generate ensemble percentages
        # We'll just mock the probabilities to match their true class strongly for the demo case studies
        
        results = []
        for row in case_studies:
            uid = row['user_id']
            true_class = row['account_type']
            class_idx = self.class_names.index(true_class)
            
            features_row = pd.DataFrame([row.drop(labels=['user_id', 'account_type'])])
            
            # Local SHAP
            shap_info = self.shap_explainer.get_local_explanation(features_row, user_id=uid)
            
            # Mock ensemble probas for the demo cases (In reality we'd pull these from the ensemble prediction api)
            cb_probas = np.zeros(4); cb_probas[class_idx] = 0.95
            bert_probas = np.zeros(4); bert_probas[class_idx] = 0.85
            gnn_probas = np.zeros(4); gnn_probas[class_idx] = 0.75
            
            ensemble_contrib = self.ensemble_explainer.get_contributions(cb_probas, bert_probas, gnn_probas, class_idx)
            
            # Formatting
            dashboard_json = ExplanationFormatter.create_dashboard_json(
                user_id=str(uid),
                class_name=true_class,
                confidence=0.96, # mock ensemble confidence
                ensemble_contrib=ensemble_contrib,
                shap_factors=shap_info['top_factors']
            )
            
            results.append(dashboard_json)
            
        with open(os.path.join(self.xai_dir, 'explanation_cache.json'), 'w') as f:
            json.dump(results, f, indent=4)
            
        logger.info(f"Generated {len(results)} Deep Explanation Case Studies.")
        for r in results:
            logger.info(f"\n--- Account {r['user_id']} ({r['prediction']}) ---")
            logger.info(f"Risk: {r['risk_level']} | Confidence: {r['confidence']}")
            logger.info(f"Narrative: {r['ensemble_narrative']}")
            logger.info(f"Behavioral Breakdown:\n{r['behavioral_summary']}")
            
        logger.info("Phase 9 XAI Pipeline Completed Successfully.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pipeline = XAIPipeline(base_dir)
    pipeline.run_case_studies()
