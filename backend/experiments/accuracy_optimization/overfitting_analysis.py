import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def run_overfitting_analysis(data_path="backend/datasets/features/master_feature_matrix.parquet", output_path="backend/experiments/accuracy_optimization/overfitting_report.json"):
    print("Running Overfitting Analysis...")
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
    
    # Train baseline CatBoost model
    print("Training baseline CatBoost model for overfitting analysis...")
    model = CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05, random_seed=42, verbose=False)
    model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=20, verbose=False)
    
    # Predict
    preds_train = model.predict(X_train)
    preds_val = model.predict(X_val)
    preds_test = model.predict(X_test)
    
    acc_train = accuracy_score(y_train, preds_train)
    acc_val = accuracy_score(y_val, preds_val)
    acc_test = accuracy_score(y_test, preds_test)
    
    f1_train = f1_score(y_train, preds_train, average='macro')
    f1_val = f1_score(y_val, preds_val, average='macro')
    f1_test = f1_score(y_test, preds_test, average='macro')
    
    prec_train = precision_score(y_train, preds_train, average='macro')
    prec_val = precision_score(y_val, preds_val, average='macro')
    
    rec_train = recall_score(y_train, preds_train, average='macro')
    rec_val = recall_score(y_val, preds_val, average='macro')
    
    # Gaps
    acc_gap = acc_train - acc_val
    f1_gap = f1_train - f1_val
    prec_gap = prec_train - prec_val
    rec_gap = rec_train - rec_val
    
    overfit_risk = float(acc_gap) > 0.05
    
    report = {
        "train_accuracy": float(acc_train),
        "validation_accuracy": float(acc_val),
        "test_accuracy": float(acc_test),
        "train_validation_accuracy_gap": float(acc_gap),
        "train_validation_f1_gap": float(f1_gap),
        "train_validation_precision_gap": float(prec_gap),
        "train_validation_recall_gap": float(rec_gap),
        "overfit_risk": overfit_risk,
        "status": "OVERFIT_RISK" if overfit_risk else "PASS"
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Overfitting report exported to {output_path}")
    return report

if __name__ == "__main__":
    run_overfitting_analysis()
