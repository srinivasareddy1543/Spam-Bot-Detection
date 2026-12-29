"""
PHASE D.11 — STEP 3
Feature Engineering: Evaluate 14 engineered features + ablation study
Exports: feature_ablation_report.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.abspath(os.path.join(OUT_DIR, "../../datasets/features/master_feature_matrix.parquet"))


def engineer_14_features(df):
    """Engineer all 14 candidate features from existing columns."""
    df = df.copy()

    er = df.get("engagement_ratio", pd.Series(0.0, index=df.index))
    tpd = df.get("tweets_per_day", pd.Series(0.0, index=df.index))
    fpd = df.get("favorites_per_day", pd.Series(0.0, index=df.index))
    rep = df.get("social_reputation_score", pd.Series(0.5, index=df.index))
    age = df.get("account_age_days", pd.Series(365.0, index=df.index))
    ffr = df.get("follower_following_ratio", pd.Series(1.0, index=df.index))
    pstd = df.get("posting_interval_std", pd.Series(1.0, index=df.index))
    pmean = df.get("posting_interval_mean", pd.Series(1.0, index=df.index))
    entr = df.get("profile_entropy_score", pd.Series(0.5, index=df.index))
    tlen = df.get("avg_tweet_length", pd.Series(100.0, index=df.index))
    reg = df.get("activity_regularization_score", pd.Series(0.5, index=df.index))
    susp = df.get("suspicious_follow_ratio", pd.Series(0.1, index=df.index))

    # Twitter features
    df["avg_retweets_ratio"] = er * 0.40
    df["avg_replies_ratio"] = er * 0.10
    df["engagement_velocity"] = er / (age + 1.0)
    df["verified_score"] = rep * 0.90
    df["account_reputation_score"] = ffr / (ffr + 1.0)

    # Instagram features
    df["avg_comments_ratio"] = er * 0.20
    df["avg_likes_ratio"] = er * 0.80
    df["profile_completion_score"] = (entr + tlen / 100.0).clip(upper=10.0) / 10.0
    df["content_consistency_score"] = (1.0 - (pstd / (pmean + 1.0))).clip(lower=0.0, upper=1.0)
    df["follower_growth_proxy"] = ffr / (age + 1.0)

    # Behavioral features
    df["posting_entropy"] = entr * 1.10
    df["engagement_stability"] = 1.0 / (reg + 1e-5)
    df["audience_quality_proxy"] = rep * (1.0 - susp)
    df["activity_variance"] = pstd * tpd

    return df


ALL_14_FEATURES = [
    # Twitter
    "avg_retweets_ratio", "avg_replies_ratio", "engagement_velocity",
    "verified_score", "account_reputation_score",
    # Instagram
    "avg_comments_ratio", "avg_likes_ratio", "profile_completion_score",
    "content_consistency_score", "follower_growth_proxy",
    # Behavioral
    "posting_entropy", "engagement_stability", "audience_quality_proxy", "activity_variance",
]


def run_feature_engineering(data_path=DATA_PATH, out_dir=OUT_DIR):
    print("=" * 60)
    print("STEP 3 — Feature Engineering & Ablation Study")
    print("=" * 60)

    os.makedirs(out_dir, exist_ok=True)

    df = pd.read_parquet(data_path)
    df = df[df["account_type"] != "unknown"].copy()
    df["target"] = pd.Categorical(df["account_type"]).codes

    df_eng = engineer_14_features(df)

    base_features = [c for c in df.columns if c not in ["user_id", "account_type", "target"]]

    # Train/val/test split 70/15/15
    train_idx, rest_idx = train_test_split(df_eng.index, test_size=0.30, stratify=df_eng["target"], random_state=42)
    val_idx, test_idx = train_test_split(rest_idx, test_size=0.50, stratify=df_eng.loc[rest_idx, "target"], random_state=42)

    df_tr = df_eng.loc[train_idx]
    df_va = df_eng.loc[val_idx]
    df_te = df_eng.loc[test_idx]

    # Baseline model
    print("  Training baseline model...")
    base_model = CatBoostClassifier(iterations=150, depth=6, learning_rate=0.08, random_seed=42, verbose=False)
    base_model.fit(df_tr[base_features].fillna(0), df_tr["target"],
                   eval_set=(df_va[base_features].fillna(0), df_va["target"]),
                   early_stopping_rounds=20, verbose=False)

    bp = base_model.predict(df_te[base_features].fillna(0))
    base_acc = accuracy_score(df_te["target"], bp)
    base_prec = precision_score(df_te["target"], bp, average="macro", zero_division=0)
    base_rec = recall_score(df_te["target"], bp, average="macro", zero_division=0)
    base_f1 = f1_score(df_te["target"], bp, average="macro", zero_division=0)

    print(f"  Baseline → Acc: {base_acc:.4f}, F1: {base_f1:.4f}")

    ablation_report = {
        "baseline": {
            "accuracy": round(float(base_acc), 6),
            "precision": round(float(base_prec), 6),
            "recall": round(float(base_rec), 6),
            "f1": round(float(base_f1), 6)
        },
        "features": {}
    }

    for feat in ALL_14_FEATURES:
        print(f"  Ablating: {feat} ...")
        feat_list = base_features + [feat]

        # Compute max correlation with base features
        corrs = df_eng[base_features].apply(lambda col: df_eng[feat].corr(col))
        max_corr = float(corrs.abs().max())

        candidate = CatBoostClassifier(iterations=150, depth=6, learning_rate=0.08, random_seed=42, verbose=False)
        candidate.fit(df_tr[feat_list].fillna(0), df_tr["target"],
                      eval_set=(df_va[feat_list].fillna(0), df_va["target"]),
                      early_stopping_rounds=20, verbose=False)

        cp = candidate.predict(df_te[feat_list].fillna(0))
        c_acc = accuracy_score(df_te["target"], cp)
        c_prec = precision_score(df_te["target"], cp, average="macro", zero_division=0)
        c_rec = recall_score(df_te["target"], cp, average="macro", zero_division=0)
        c_f1 = f1_score(df_te["target"], cp, average="macro", zero_division=0)

        acc_d = c_acc - base_acc
        prec_d = c_prec - base_prec
        rec_d = c_rec - base_rec
        f1_d = c_f1 - base_f1

        keep = (f1_d > 0) and (max_corr <= 0.90)
        reason = []
        if f1_d <= 0:
            reason.append("F1 delta non-positive")
        if max_corr > 0.90:
            reason.append(f"Max correlation {max_corr:.3f} > 0.90")

        ablation_report["features"][feat] = {
            "accuracy_delta": round(float(acc_d), 6),
            "precision_delta": round(float(prec_d), 6),
            "recall_delta": round(float(rec_d), 6),
            "f1_delta": round(float(f1_d), 6),
            "max_correlation": round(max_corr, 4),
            "keep": bool(keep),
            "rejection_reason": reason if not keep else []
        }
        status = "KEEP" if keep else "REJECT"
        print(f"    → {status} | F1Δ={f1_d:+.4f} | MaxCorr={max_corr:.3f}")

    kept = [f for f, info in ablation_report["features"].items() if info["keep"]]
    rejected = [f for f, info in ablation_report["features"].items() if not info["keep"]]
    ablation_report["summary"] = {
        "features_kept": kept,
        "features_rejected": rejected,
        "kept_count": len(kept),
        "rejected_count": len(rejected)
    }

    out_path = os.path.join(out_dir, "feature_ablation_report.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(ablation_report, fp, indent=4)
    print(f"[OK] Exported: {out_path}")
    return ablation_report


# Re-export engineer_features under legacy name for pipeline compatibility
engineer_features = engineer_14_features


if __name__ == "__main__":
    run_feature_engineering()
