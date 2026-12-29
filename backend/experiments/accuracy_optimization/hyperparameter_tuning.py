"""
PHASE D.11 — STEP 5
Hyperparameter Tuning with Optuna Bayesian Optimization
Tunes: depth, learning_rate, iterations, l2_leaf_reg, bagging_temperature, random_strength
Exports: best_catboost_params.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from catboost import CatBoostClassifier
import optuna

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(OUT_DIR, "../../datasets/features/master_feature_matrix.parquet"))


def run_hyperparameter_tuning(data_path=DATA_PATH, out_dir=OUT_DIR, n_trials=20):
    print("=" * 60)
    print("STEP 5 — Hyperparameter Tuning (Optuna Bayesian Optimization)")
    print("=" * 60)

    os.makedirs(out_dir, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df = pd.read_parquet(data_path)
    df = df[df["account_type"] != "unknown"].copy()
    df["target"] = pd.Categorical(df["account_type"]).codes

    feature_cols = [c for c in df.columns if c not in ["user_id", "account_type", "target"]]
    X = df[feature_cols].fillna(0)
    y = df["target"]

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, stratify=y_train_val, random_state=42)

    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    print(f"  Running {n_trials} Optuna trials...")

    trial_log = []

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 200, 600),
            "depth": trial.suggest_int("depth", 4, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.01, 10.0, log=True),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.5),
            "random_strength": trial.suggest_float("random_strength", 1e-9, 10.0, log=True),
            "random_seed": 42,
            "verbose": False,
        }
        model = CatBoostClassifier(**params)
        model.fit(X_train, y_train, eval_set=(X_val, y_val), early_stopping_rounds=20, verbose=False)
        preds = model.predict(X_val)
        score = f1_score(y_val, preds, average="macro", zero_division=0)
        trial_log.append({"trial": trial.number, "params": {k: v for k, v in params.items() if k != "verbose"}, "val_f1": round(score, 6)})
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_val_f1 = study.best_value
    best_params["random_seed"] = 42
    best_params["verbose"] = False

    print(f"\n  Best Val F1: {best_val_f1:.4f}")
    print(f"  Best params: {best_params}")

    # Retrain with best params and evaluate on test set
    print("  Retraining optimized CatBoost on full train+val set...")
    final_model = CatBoostClassifier(**best_params)
    final_model.fit(X_train_val, y_train_val, verbose=False)
    test_preds = final_model.predict(X_test)
    test_f1 = f1_score(y_test, test_preds, average="macro", zero_division=0)
    print(f"  Test F1 (optimized model): {test_f1:.4f}")

    # Save model
    model_dir = os.path.join(out_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "catboost_experimental.cbm")
    final_model.save_model(model_path)
    print(f"  [OK] Saved experimental model: {model_path}")

    report = {
        "phase": "D.11 Step 5",
        "n_trials": n_trials,
        "best_params": {k: v for k, v in best_params.items() if k not in ["verbose"]},
        "best_val_f1": round(float(best_val_f1), 6),
        "test_f1": round(float(test_f1), 6),
        "trial_log": trial_log,
        "model_saved": model_path
    }

    out_path = os.path.join(out_dir, "best_catboost_params.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=4)
    print(f"[OK] Exported: {out_path}")
    return report


if __name__ == "__main__":
    run_hyperparameter_tuning()
