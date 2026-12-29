import optuna
import logging
import numpy as np
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)

class CatBoostTuner:
    
    @staticmethod
    def tune(X_train, y_train, X_val, y_val, n_trials=20):
        logger.info(f"Starting Optuna hyperparameter tuning for {n_trials} trials...")
        
        def objective(trial):
            params = {
                'iterations': trial.suggest_int('iterations', 100, 500),
                'depth': trial.suggest_int('depth', 4, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-3, 10.0, log=True),
                'border_count': trial.suggest_int('border_count', 32, 255),
                'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
                'random_seed': 42,
                'verbose': False,
                'eval_metric': 'MultiClass',
                'task_type': 'CPU' # default fallback
            }
            
            model = CatBoostClassifier(**params)
            model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=20, verbose=False)
            
            preds = model.predict(X_val)
            macro_f1 = f1_score(y_val, preds, average='macro')
            
            return macro_f1
            
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        logger.info(f"Best Optuna Trial: {study.best_trial.value}")
        return study.best_trial.params
