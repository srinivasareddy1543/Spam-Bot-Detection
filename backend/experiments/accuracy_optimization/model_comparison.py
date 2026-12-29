import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from catboost import CatBoostClassifier
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def compute_metrics(y_true, y_pred, y_probas):
    """Computes standard metrics, including binary FPR/FNR."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro')
    rec = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    
    try:
        auc = roc_auc_score(y_true, y_probas, multi_class='ovr')
    except Exception:
        auc = 0.5
        
    # FPR/FNR calculation (binary mapping: 0=genuine, 1/2/3=bots)
    y_true_bin = np.where(y_true == 0, 0, 1)
    y_pred_bin = np.where(y_pred == 0, 0, 1)
    
    cm = confusion_matrix(y_true_bin, y_pred_bin)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    else:
        fpr, fnr = 0.0, 0.0
        
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(auc),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr)
    }

def run_model_comparison(data_path="backend/datasets/features/master_feature_matrix.parquet", output_path="backend/experiments/accuracy_optimization/model_comparison.json"):
    print("Running Model Comparison Suite...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Master feature matrix not found at {data_path}")
        
    df = pd.read_parquet(data_path)
    df = df[df['account_type'] != 'unknown'].copy()
    
    # Target encoding
    df['target'] = pd.Categorical(df['account_type']).codes
    feature_cols = [c for c in df.columns if c not in ['user_id', 'account_type', 'target']]
    
    X = df[feature_cols]
    y = df['target']
    
    # Splits (70/15/15)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, stratify=y_train_val, random_state=42)
    
    models = {
        "CatBoost": CatBoostClassifier(iterations=150, depth=6, learning_rate=0.1, random_seed=42, verbose=False),
        "XGBoost": xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='mlogloss'),
        "LightGBM": lgb.LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=42, verbose=-1),
        "RandomForest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=150, max_depth=8, random_state=42)
    }
    
    comparison = {}
    
    for name, model in models.items():
        print(f"  Training & Evaluating model: {name}...")
        
        # Train
        model.fit(X_train, y_train)
        
        # Predict
        preds = model.predict(X_test)
        probas = model.predict_proba(X_test)
        
        # Resolve 2D output shape of XGBoost predict if needed
        if len(preds.shape) > 1 and preds.shape[1] == 1:
            preds = preds.flatten()
            
        metrics = compute_metrics(y_test.values, preds, probas)
        comparison[name] = metrics
        print(f"    {name} F1: {metrics['f1']:.4f}, FPR: {metrics['false_positive_rate']:.4f}")
        
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=4)
        
    print(f"Model comparison report exported to {output_path}")
    return comparison

if __name__ == "__main__":
    run_model_comparison()
