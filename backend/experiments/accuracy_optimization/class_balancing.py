"""
PHASE D.11 — STEP 4
Class Balancing: SMOTE, BorderlineSMOTE, ADASYN with 5-fold CV
Exports: class_balancing_report.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(OUT_DIR, "../../datasets/features/master_feature_matrix.parquet"))


def _cv_metrics(X, y, strategy="none", n_splits=5):
    """Run 5-fold CV with optional oversampling, return mean metrics."""
    from sklearn.model_selection import StratifiedKFold

    kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    metrics_list = []

    for fold, (tr_idx, te_idx) in enumerate(kf.split(X, y)):
        X_tr, X_te = X.iloc[tr_idx].copy(), X.iloc[te_idx].copy()
        y_tr, y_te = y.iloc[tr_idx].copy(), y.iloc[te_idx].copy()

        X_tr_res, y_tr_res = X_tr, y_tr

        if strategy == "smote":
            try:
                from imblearn.over_sampling import SMOTE
                sm = SMOTE(random_state=42, k_neighbors=min(5, min(y_tr.value_counts()) - 1))
                X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)
            except Exception as e:
                print(f"    [SMOTE fold {fold+1} failed: {e}] — using original")

        elif strategy == "borderline_smote":
            try:
                from imblearn.over_sampling import BorderlineSMOTE
                bsm = BorderlineSMOTE(random_state=42, k_neighbors=min(5, min(y_tr.value_counts()) - 1))
                X_tr_res, y_tr_res = bsm.fit_resample(X_tr, y_tr)
            except Exception as e:
                print(f"    [BorderlineSMOTE fold {fold+1} failed: {e}] — using original")

        elif strategy == "adasyn":
            try:
                from imblearn.over_sampling import ADASYN
                ada = ADASYN(random_state=42, n_neighbors=min(5, min(y_tr.value_counts()) - 1))
                X_tr_res, y_tr_res = ada.fit_resample(X_tr, y_tr)
            except Exception as e:
                print(f"    [ADASYN fold {fold+1} failed: {e}] — using original")

        model = CatBoostClassifier(iterations=150, depth=6, learning_rate=0.08, random_seed=42, verbose=False)
        model.fit(X_tr_res, y_tr_res, verbose=False)
        preds = model.predict(X_te)

        metrics_list.append({
            "accuracy": accuracy_score(y_te, preds),
            "precision": precision_score(y_te, preds, average="macro", zero_division=0),
            "recall": recall_score(y_te, preds, average="macro", zero_division=0),
            "f1": f1_score(y_te, preds, average="macro", zero_division=0),
        })

    avg = {
        "mean_accuracy": round(float(np.mean([m["accuracy"] for m in metrics_list])), 6),
        "mean_precision": round(float(np.mean([m["precision"] for m in metrics_list])), 6),
        "mean_recall": round(float(np.mean([m["recall"] for m in metrics_list])), 6),
        "mean_f1": round(float(np.mean([m["f1"] for m in metrics_list])), 6),
        "std_f1": round(float(np.std([m["f1"] for m in metrics_list])), 6),
        "fold_f1_scores": [round(float(m["f1"]), 6) for m in metrics_list]
    }
    return avg


def run_class_balancing(data_path=DATA_PATH, out_dir=OUT_DIR):
    print("=" * 60)
    print("STEP 4 — Class Balancing Comparison (5-Fold CV)")
    print("=" * 60)

    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_parquet(data_path)
    df = df[df["account_type"] != "unknown"].copy()
    df["target"] = pd.Categorical(df["account_type"]).codes

    feature_cols = [c for c in df.columns if c not in ["user_id", "account_type", "target"]]
    X = df[feature_cols].fillna(0)
    y = df["target"]

    strategies = ["none", "smote", "borderline_smote", "adasyn"]
    results = {}

    for strategy in strategies:
        print(f"  Running 5-fold CV with strategy: {strategy} ...")
        metrics = _cv_metrics(X, y, strategy=strategy)
        results[strategy] = metrics
        print(f"    Mean F1: {metrics['mean_f1']:.4f} ± {metrics['std_f1']:.4f}")

    # Select best
    best_strategy = max(results, key=lambda s: results[s]["mean_f1"])
    print(f"\n  Best strategy: {best_strategy} (F1={results[best_strategy]['mean_f1']:.4f})")

    report = {
        "phase": "D.11 Step 4",
        "n_folds": 5,
        "strategies_evaluated": strategies,
        "results": results,
        "best_strategy": best_strategy,
        "best_mean_f1": results[best_strategy]["mean_f1"],
        "recommendation": f"Use '{best_strategy}' for training — highest 5-fold CV F1."
    }

    out_path = os.path.join(out_dir, "class_balancing_report.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=4)
    print(f"[OK] Exported: {out_path}")
    return report


if __name__ == "__main__":
    run_class_balancing()
