import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, ADASYN

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def run_class_balancing_comparison(data_path="backend/datasets/features/master_feature_matrix.parquet", output_path="backend/experiments/accuracy_optimization/class_balancing_comparison.json"):
    print("Running Class Balancing Comparison...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Master feature matrix not found at {data_path}")
        
    df = pd.read_parquet(data_path)
    df = df[df['account_type'] != 'unknown'].copy()
    
    # Target encoding
    df['target'] = pd.Categorical(df['account_type']).codes
    feature_cols = [c for c in df.columns if c not in ['user_id', 'account_type', 'target']]
    
    X = df[feature_cols].values
    y = df['target'].values
    
    # 3-Fold CV for speed and stability
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    methods = {
        "None": None,
        "SMOTE": SMOTE(random_state=42),
        "Borderline_SMOTE": BorderlineSMOTE(random_state=42),
        "ADASYN": ADASYN(random_state=42)
    }
    
    results = {}
    
    for name, sampler in methods.items():
        print(f"  Evaluating method: {name}...")
        
        accs = []
        precs = []
        recs = []
        f1s = []
        fprs = []
        
        for train_idx, val_idx in skf.split(X, y):
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]
            
            # Apply balancing sampler
            if sampler is not None:
                try:
                    X_res, y_res = sampler.fit_resample(X_train, y_train)
                except Exception as e:
                    print(f"    Sampler failed: {e}. Falling back to original.")
                    X_res, y_res = X_train, y_train
            else:
                X_res, y_res = X_train, y_train
                
            # Train a fast CatBoost model
            model = CatBoostClassifier(iterations=80, depth=5, learning_rate=0.1, random_seed=42, verbose=False)
            model.fit(X_res, y_res, verbose=False)
            
            preds = model.predict(X_val)
            
            accs.append(accuracy_score(y_val, preds))
            precs.append(precision_score(y_val, preds, average='macro'))
            recs.append(recall_score(y_val, preds, average='macro'))
            f1s.append(f1_score(y_val, preds, average='macro'))
            
            # FPR calculation (binary mapping: 0=genuine, 1/2/3=bots)
            # Class mapping: 0=genuine_user, 1=fake_follower, 2=social_spambot, 3=traditional_spambot
            y_val_bin = np.where(y_val == 0, 0, 1)
            preds_bin = np.where(preds == 0, 0, 1)
            cm = confusion_matrix(y_val_bin, preds_bin)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            else:
                fpr = 0.0
            fprs.append(fpr)
            
        results[name] = {
            "accuracy": float(np.mean(accs)),
            "precision": float(np.mean(precs)),
            "recall": float(np.mean(recs)),
            "f1": float(np.mean(f1s)),
            "false_positive_rate": float(np.mean(fprs))
        }
        print(f"    F1: {results[name]['f1']:.4f}, FPR: {results[name]['false_positive_rate']:.4f}")
        
    # Select best balancing strategy
    # Primary: Maximize F1. Secondary: Minimize FPR.
    best_name = None
    best_f1 = -1.0
    best_fpr = 1.0
    
    for name, metrics in results.items():
        f1 = metrics["f1"]
        fpr = metrics["false_positive_rate"]
        
        if f1 > best_f1:
            best_f1 = f1
            best_fpr = fpr
            best_name = name
        elif f1 == best_f1:
            if fpr < best_fpr:
                best_fpr = fpr
                best_name = name
                
    output = {
        "best_strategy": best_name,
        "f1_score": best_f1,
        "false_positive_rate": best_fpr,
        "comparison": results
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=4)
        
    print(f"Class balancing report exported to {output_path}. Selected strategy: {best_name}")
    return output

if __name__ == "__main__":
    run_class_balancing_comparison()
