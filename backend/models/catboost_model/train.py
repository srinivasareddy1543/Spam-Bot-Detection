import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, Pool

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.catboost_model.hyperparameter_tuning import CatBoostTuner
from models.catboost_model.evaluate import ModelEvaluator
from models.catboost_model.save_load import ModelIO
from models.catboost_model.shap_analysis import ShapAnalyzer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CatBoostTrainer:
    def __init__(self, data_path: str, output_base: str):
        self.data_path = data_path
        self.output_base = output_base
        self.checkpoints_dir = os.path.join(output_base, "checkpoints")
        self.reports_dir = os.path.join(os.path.dirname(os.path.dirname(output_base)), "experiments", "catboost_reports")
        self.predictions_dir = os.path.join(output_base, "predictions")
        
        os.makedirs(self.checkpoints_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        os.makedirs(self.predictions_dir, exist_ok=True)
        
    def run(self):
        logger.info("Loading master feature matrix...")
        df = pd.read_parquet(self.data_path)
        
        if 'account_type' not in df.columns:
            logger.error("Target column 'account_type' not found!")
            return
            
        # Filter unknown classes for training if necessary
        df = df[df['account_type'] != 'unknown']
            
        # Encode targets
        df['account_type'] = pd.Categorical(df['account_type'])
        class_names = df['account_type'].cat.categories.tolist()
        df['target'] = df['account_type'].cat.codes
        
        X = df.drop(columns=['user_id', 'account_type', 'target'])
        y = df['target']
        
        # Save feature list
        feature_names = X.columns.tolist()
        
        # 70/15/15 Split
        logger.info("Performing 70/15/15 stratified split...")
        X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
        
        # 15 / 85 = ~0.176 for the remaining 15% validation
        X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, stratify=y_train_val, random_state=42)
        
        logger.info(f"Train size: {len(X_train)}, Val size: {len(X_val)}, Test size: {len(X_test)}")
        
        # Save indices for reproducibility
        np.save(os.path.join(self.checkpoints_dir, "train_idx.npy"), X_train.index.values)
        np.save(os.path.join(self.checkpoints_dir, "val_idx.npy"), X_val.index.values)
        np.save(os.path.join(self.checkpoints_dir, "test_idx.npy"), X_test.index.values)
        
        # Tune Hyperparameters
        best_params = CatBoostTuner.tune(X_train, y_train, X_val, y_val, n_trials=10) # 10 for speed, usually 20+
        
        # Add static params
        best_params['random_seed'] = 42
        best_params['eval_metric'] = 'MultiClass'
        best_params['task_type'] = 'CPU'
        
        # Train Final Model
        logger.info("Training final CatBoost model with best params...")
        model = CatBoostClassifier(**best_params)
        
        train_pool = Pool(X_train, y_train)
        val_pool = Pool(X_val, y_val)
        
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=30, verbose=100)
        
        # Evaluate
        metrics = ModelEvaluator.evaluate(model, X_test, y_test, class_names, self.reports_dir)
        
        # Feature Importance (Native)
        fi = pd.Series(model.get_feature_importance(), index=feature_names).sort_values(ascending=False)
        fi.head(20).to_csv(os.path.join(self.reports_dir, 'top_20_features.csv'))
        
        # SHAP Analysis
        ShapAnalyzer.analyze(model, X_train, X_test, feature_names, class_names, self.reports_dir)
        
        # Export Predictions for Ensemble
        logger.info("Exporting probabilities for Ensemble...")
        np.save(os.path.join(self.predictions_dir, "train_probas.npy"), model.predict_proba(X_train))
        np.save(os.path.join(self.predictions_dir, "val_probas.npy"), model.predict_proba(X_val))
        np.save(os.path.join(self.predictions_dir, "test_probas.npy"), model.predict_proba(X_test))
        
        # Save actual targets for ensemble training
        np.save(os.path.join(self.predictions_dir, "train_targets.npy"), y_train.values)
        np.save(os.path.join(self.predictions_dir, "val_targets.npy"), y_val.values)
        np.save(os.path.join(self.predictions_dir, "test_targets.npy"), y_test.values)
        
        # Save Model
        ModelIO.save_model(model, feature_names, best_params, metrics, self.checkpoints_dir)
        
        logger.info(f"Phase 5 Complete. Final Test Accuracy: {metrics['accuracy']:.4f}, Macro F1: {metrics['macro_f1']:.4f}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_path = os.path.join(base_dir, 'datasets', 'features', 'master_feature_matrix.parquet')
    output_base = os.path.join(base_dir, 'models', 'catboost_model')
    
    trainer = CatBoostTrainer(data_path, output_base)
    trainer.run()
