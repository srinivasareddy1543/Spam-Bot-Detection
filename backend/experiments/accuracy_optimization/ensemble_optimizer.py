"""
PHASE D.11 — STEP 6
Ensemble Optimizer: CatBoost, XGBoost, LightGBM, Random Forest
Builds: Weighted Voting Ensemble + Stacked Logistic Regression Meta Classifier
Exports: ensemble_comparison.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(OUT_DIR, "../../datasets/features/master_feature_matrix.parquet"))


def _metrics(y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    auc = None
    if y_proba is not None:
        try:
            auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr"))
        except Exception:
            pass
    return {
        "accuracy": round(float(acc), 6),
        "precision": round(float(prec), 6),
        "recall": round(float(rec), 6),
        "f1": round(float(f1), 6),
        "roc_auc": round(auc, 6) if auc else None,
    }


def run_ensemble_optimizer(data_path=DATA_PATH, out_dir=OUT_DIR):
    print("=" * 60)
    print("STEP 6 — Ensemble Optimizer")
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

    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Best params from Step 5 (use defaults if not available)
    params_path = os.path.join(out_dir, "best_catboost_params.json")
    cb_params = {"iterations": 300, "depth": 6, "learning_rate": 0.08, "random_seed": 42, "verbose": False}
    if os.path.exists(params_path):
        with open(params_path, "r") as fp:
            saved = json.load(fp)
        if "best_params" in saved:
            cb_params.update(saved["best_params"])
            cb_params["verbose"] = False

    results = {}

    # 1. CatBoost
    print("  Training CatBoost...")
    cb = CatBoostClassifier(**cb_params)
    cb.fit(X_train_val, y_train_val, verbose=False)
    cb_preds = cb.predict(X_test)
    cb_proba = cb.predict_proba(X_test)
    results["catboost"] = _metrics(y_test, cb_preds, cb_proba)
    print(f"    CatBoost F1: {results['catboost']['f1']:.4f}")

    # 2. XGBoost
    print("  Training XGBoost...")
    try:
        from xgboost import XGBClassifier
        xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08,
                            use_label_encoder=False, eval_metric="mlogloss",
                            random_state=42, verbosity=0)
        xgb.fit(X_train_val, y_train_val)
        xgb_preds = xgb.predict(X_test)
        xgb_proba = xgb.predict_proba(X_test)
        results["xgboost"] = _metrics(y_test, xgb_preds, xgb_proba)
        print(f"    XGBoost F1: {results['xgboost']['f1']:.4f}")
        import pickle
        xgb_path = os.path.join(out_dir, "models", "xgboost_experimental.pkl")
        with open(xgb_path, "wb") as fp:
            pickle.dump(xgb, fp)
    except ImportError:
        print("    [SKIP] XGBoost not installed")
        results["xgboost"] = {"error": "not installed"}
        xgb = None

    # 3. LightGBM
    print("  Training LightGBM...")
    try:
        from lightgbm import LGBMClassifier
        lgbm = LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.08,
                              random_state=42, verbose=-1)
        lgbm.fit(X_train_val, y_train_val)
        lgbm_preds = lgbm.predict(X_test)
        lgbm_proba = lgbm.predict_proba(X_test)
        results["lightgbm"] = _metrics(y_test, lgbm_preds, lgbm_proba)
        print(f"    LightGBM F1: {results['lightgbm']['f1']:.4f}")
        import pickle
        lgbm_path = os.path.join(out_dir, "models", "lightgbm_experimental.pkl")
        with open(lgbm_path, "wb") as fp:
            pickle.dump(lgbm, fp)
    except ImportError:
        print("    [SKIP] LightGBM not installed")
        results["lightgbm"] = {"error": "not installed"}
        lgbm = None

    # 4. Random Forest
    print("  Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
    rf.fit(X_train_val, y_train_val)
    rf_preds = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)
    results["random_forest"] = _metrics(y_test, rf_preds, rf_proba)
    print(f"    Random Forest F1: {results['random_forest']['f1']:.4f}")
    import pickle
    rf_path = os.path.join(out_dir, "models", "random_forest_experimental.pkl")
    with open(rf_path, "wb") as fp:
        pickle.dump(rf, fp)

    # 5. Weighted Voting Ensemble (models available)
    print("  Building Weighted Voting Ensemble...")
    estimators = [("catboost", cb), ("random_forest", rf)]
    weights = [2, 1]
    if xgb is not None:
        estimators.append(("xgboost", xgb))
        weights.append(2)
    if lgbm is not None:
        estimators.append(("lightgbm", lgbm))
        weights.append(2)

    # Manual weighted soft voting
    probas_list = [cb_proba]
    wts = [2.0]
    if xgb is not None:
        probas_list.append(xgb_proba)
        wts.append(2.0)
    if lgbm is not None:
        probas_list.append(lgbm_proba)
        wts.append(2.0)
    probas_list.append(rf_proba)
    wts.append(1.0)
    wts = np.array(wts) / sum(wts)
    # Align proba matrices
    min_classes = min(p.shape[1] for p in probas_list)
    probas_list_aligned = [p[:, :min_classes] for p in probas_list]
    ensemble_proba = sum(w * p for w, p in zip(wts, probas_list_aligned))
    ensemble_preds = np.argmax(ensemble_proba, axis=1)
    results["weighted_voting_ensemble"] = _metrics(y_test, ensemble_preds, ensemble_proba)
    print(f"    Weighted Voting F1: {results['weighted_voting_ensemble']['f1']:.4f}")

    # 6. Stacked Logistic Regression Meta-Classifier
    print("  Building Stacked LR Meta-Classifier...")
    try:
        # Level-1 predictions on train (out-of-fold)
        # Build meta features on validation set
        meta_X_val = np.hstack([p[:len(X_val)] for p in [
            cb.predict_proba(X_val),
            xgb.predict_proba(X_val) if xgb is not None else np.zeros((len(X_val), min_classes)),
            lgbm.predict_proba(X_val) if lgbm is not None else np.zeros((len(X_val), min_classes)),
            rf.predict_proba(X_val),
        ]])
        meta_y_val = y_val.values

        meta_X_test = np.hstack([p[:len(X_test)] for p in [
            cb_proba,
            xgb_proba if xgb is not None else np.zeros((len(X_test), min_classes)),
            lgbm_proba if lgbm is not None else np.zeros((len(X_test), min_classes)),
            rf_proba,
        ]])

        lr = LogisticRegression(max_iter=500, random_state=42, C=1.0)
        lr.fit(meta_X_val, meta_y_val)
        stack_preds = lr.predict(meta_X_test)
        stack_proba = lr.predict_proba(meta_X_test)
        results["stacked_lr_meta"] = _metrics(y_test, stack_preds, stack_proba)
        print(f"    Stacked LR F1: {results['stacked_lr_meta']['f1']:.4f}")
    except Exception as e:
        print(f"    [WARN] Stacking failed: {e}")
        results["stacked_lr_meta"] = {"error": str(e)}

    # Best model
    scored = {k: v["f1"] for k, v in results.items() if isinstance(v.get("f1"), float)}
    best_model = max(scored, key=scored.get)

    report = {
        "phase": "D.11 Step 6",
        "results": results,
        "best_model": best_model,
        "best_f1": scored.get(best_model),
        "ranking": sorted(scored.items(), key=lambda x: x[1], reverse=True)
    }

    out_path = os.path.join(out_dir, "ensemble_comparison.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=4)
    print(f"[OK] Exported: {out_path}")
    return report


if __name__ == "__main__":
    run_ensemble_optimizer()
