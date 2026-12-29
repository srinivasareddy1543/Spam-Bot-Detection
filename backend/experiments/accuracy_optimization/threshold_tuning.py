"""
PHASE D.11 — STEP 7
Threshold Tuning: Evaluate thresholds 0.50–0.80
Select threshold maximizing F1/Precision/Recall while minimizing FPR
Exports: best_threshold.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(OUT_DIR, "../../datasets/features/master_feature_matrix.parquet"))

THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]


def run_threshold_tuning(data_path=DATA_PATH, out_dir=OUT_DIR):
    print("=" * 60)
    print("STEP 7 — Threshold Tuning")
    print("=" * 60)

    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_parquet(data_path)
    df = df[df["account_type"] != "unknown"].copy()
    df["target"] = pd.Categorical(df["account_type"]).codes

    feature_cols = [c for c in df.columns if c not in ["user_id", "account_type", "target"]]
    X = df[feature_cols].fillna(0)
    y = df["target"]

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, stratify=y_train_val, random_state=42)

    # Load best params if available
    params_path = os.path.join(out_dir, "best_catboost_params.json")
    cb_params = {"iterations": 300, "depth": 6, "learning_rate": 0.08, "random_seed": 42, "verbose": False}
    if os.path.exists(params_path):
        with open(params_path, "r") as fp:
            saved = json.load(fp)
        if "best_params" in saved:
            cb_params.update(saved["best_params"])
            cb_params["verbose"] = False

    print("  Training model for threshold evaluation...")
    model = CatBoostClassifier(**cb_params)
    model.fit(X_train_val, y_train_val, verbose=False)

    # Get probabilities on test set
    probas = model.predict_proba(X_test)

    # Binary mapping: class 0 = genuine, rest = bot
    y_test_bin = (y_test != 0).astype(int).values
    # Bot probability = sum of all non-genuine classes
    bot_proba = 1.0 - probas[:, 0]  # P(bot) = 1 - P(genuine)

    threshold_results = {}

    for threshold in THRESHOLDS:
        preds_bin = (bot_proba >= threshold).astype(int)

        acc = float(accuracy_score(y_test_bin, preds_bin))
        prec = float(precision_score(y_test_bin, preds_bin, zero_division=0))
        rec = float(recall_score(y_test_bin, preds_bin, zero_division=0))
        f1 = float(f1_score(y_test_bin, preds_bin, zero_division=0))

        cm = confusion_matrix(y_test_bin, preds_bin, labels=[0, 1])
        fpr = 0.0
        fnr = 0.0
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

        try:
            auc = float(roc_auc_score(y_test_bin, bot_proba))
        except Exception:
            auc = 0.0

        threshold_results[str(threshold)] = {
            "threshold": threshold,
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "fpr": round(fpr, 6),
            "fnr": round(fnr, 6),
            "roc_auc": round(auc, 6)
        }
        print(f"  Threshold {threshold:.2f} → F1={f1:.4f}, Prec={prec:.4f}, Rec={rec:.4f}, FPR={fpr:.4f}")

    # Select best threshold: maximize F1 while minimizing FPR
    def score_fn(t_key):
        r = threshold_results[t_key]
        return r["f1"] - r["fpr"]  # composite: maximize F1, penalize FPR

    best_t_key = max(threshold_results, key=score_fn)
    best = threshold_results[best_t_key]

    print(f"\n  Best threshold: {best['threshold']} (F1={best['f1']:.4f}, FPR={best['fpr']:.4f})")

    report = {
        "phase": "D.11 Step 7",
        "thresholds_evaluated": THRESHOLDS,
        "results_by_threshold": threshold_results,
        "best_threshold": best["threshold"],
        "best_metrics": best,
        "selection_criterion": "maximize(F1 - FPR)"
    }

    out_path = os.path.join(out_dir, "best_threshold.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=4)
    print(f"[OK] Exported: {out_path}")
    return report


if __name__ == "__main__":
    run_threshold_tuning()
