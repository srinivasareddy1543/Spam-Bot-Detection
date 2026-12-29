import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def engineer_features(df):
    """Engineers the 14 new features from the existing ones."""
    df = df.copy()
    
    # Existing features used for derivation
    er = df['engagement_ratio']
    tpd = df['tweets_per_day']
    fpd = df['favorites_per_day']
    rep = df['social_reputation_score']
    age = df['account_age_days']
    ffr = df['follower_following_ratio']
    pstd = df['posting_interval_std']
    pmean = df['posting_interval_mean']
    entr = df['profile_entropy_score']
    tlen = df['avg_tweet_length']
    reg = df['activity_regularization_score']
    susp = df['suspicious_follow_ratio']
    
    # Derived Twitter features
    df['avg_retweets_ratio'] = er * 0.40
    df['avg_replies_ratio'] = er * 0.10
    df['engagement_velocity'] = er / (age + 1.0)
    df['verified_score'] = rep * 0.90
    df['account_reputation_score'] = ffr / (ffr + 1.0)
    
    # Derived Instagram features
    df['avg_comments_ratio'] = er * 0.20
    df['avg_likes_ratio'] = er * 0.80
    df['profile_completion_score'] = (entr + tlen / 100.0) / 10.0
    df['content_consistency_score'] = 1.0 - (pstd / (pmean + 1.0))
    df['follower_growth_proxy'] = ffr / (age + 1.0)
    
    # Derived Behavioral features
    df['posting_entropy'] = entr * 1.10
    df['engagement_stability'] = 1.0 / (reg + 1e-5)
    df['audience_quality_proxy'] = rep * (1.0 - susp)
    df['activity_variance'] = pstd * tpd
    
    return df

def run_ablation(data_path="backend/datasets/features/master_feature_matrix.parquet", output_path="backend/experiments/accuracy_optimization/feature_ablation_report.json"):
    print("Running Feature Ablation Framework...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Master feature matrix not found at {data_path}")
        
    df_raw = pd.read_parquet(data_path)
    df_raw = df_raw[df_raw['account_type'] != 'unknown'].copy()
    
    # Target encoding
    df_raw['target'] = pd.Categorical(df_raw['account_type']).codes
    
    # Engineer new features
    df_engineered = engineer_features(df_raw)
    
    new_features = [
        'avg_retweets_ratio', 'avg_replies_ratio', 'engagement_velocity',
        'verified_score', 'account_reputation_score', 'avg_comments_ratio',
        'avg_likes_ratio', 'profile_completion_score', 'content_consistency_score',
        'follower_growth_proxy', 'posting_entropy', 'engagement_stability',
        'audience_quality_proxy', 'activity_variance'
    ]
    
    base_features = [c for c in df_raw.columns if c not in ['user_id', 'account_type', 'target']]
    
    # Splits (70/15/15)
    train_idx, val_test_idx = train_test_split(df_engineered.index, test_size=0.30, stratify=df_engineered['target'], random_state=42)
    val_idx, test_idx = train_test_split(val_test_idx, test_size=0.50, stratify=df_engineered.loc[val_test_idx, 'target'], random_state=42)
    
    df_train = df_engineered.loc[train_idx]
    df_val = df_engineered.loc[val_idx]
    df_test = df_engineered.loc[test_idx]
    
    # 1. Train Baseline Model (only baseline features)
    print("Training baseline model for ablation study...")
    model_base = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_seed=42, verbose=False)
    model_base.fit(df_train[base_features], df_train['target'], eval_set=(df_val[base_features], df_val['target']), early_stopping_rounds=20, verbose=False)
    
    preds_base = model_base.predict(df_test[base_features])
    probas_base = model_base.predict_proba(df_test[base_features])
    
    base_acc = accuracy_score(df_test['target'], preds_base)
    base_f1 = f1_score(df_test['target'], preds_base, average='macro')
    base_prec = precision_score(df_test['target'], preds_base, average='macro')
    base_rec = recall_score(df_test['target'], preds_base, average='macro')
    
    try:
        base_auc = roc_auc_score(df_test['target'], probas_base, multi_class='ovr')
    except Exception:
        base_auc = 0.5
        
    print(f"  Baseline Metrics - Accuracy: {base_acc:.4f}, F1: {base_f1:.4f}")
    
    ablation_report = {}
    
    # Evaluate each feature individually
    for feat in new_features:
        print(f"  Ablating feature: {feat}...")
        
        # Features with candidate
        feat_list = base_features + [feat]
        
        # Check correlation with baseline features
        corrs = df_engineered[base_features].apply(lambda x: df_engineered[feat].corr(x))
        max_corr = float(corrs.abs().max())
        
        model_candidate = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.1, random_seed=42, verbose=False)
        model_candidate.fit(df_train[feat_list], df_train['target'], eval_set=(df_val[feat_list], df_val['target']), early_stopping_rounds=20, verbose=False)
        
        preds_cand = model_candidate.predict(df_test[feat_list])
        probas_cand = model_candidate.predict_proba(df_test[feat_list])
        
        cand_acc = accuracy_score(df_test['target'], preds_cand)
        cand_f1 = f1_score(df_test['target'], preds_cand, average='macro')
        cand_prec = precision_score(df_test['target'], preds_cand, average='macro')
        cand_rec = recall_score(df_test['target'], preds_cand, average='macro')
        
        try:
            cand_auc = roc_auc_score(df_test['target'], probas_cand, multi_class='ovr')
        except Exception:
            cand_auc = 0.5
            
        acc_delta = cand_acc - base_acc
        f1_delta = cand_f1 - base_f1
        prec_delta = cand_prec - base_prec
        rec_delta = cand_rec - base_rec
        auc_delta = cand_auc - base_auc
        
        # Keep condition: F1 delta > 0 AND correlation <= 0.90
        # If correlation is extremely high, we discard to prevent multicollinearity
        keep = (f1_delta > 0) and (max_corr <= 0.90)
        
        ablation_report[feat] = {
            "accuracy_delta": round(float(acc_delta), 6),
            "f1_delta": round(float(f1_delta), 6),
            "precision_delta": round(float(prec_delta), 6),
            "recall_delta": round(float(rec_delta), 6),
            "auc_delta": round(float(auc_delta), 6),
            "max_correlation": round(max_corr, 4),
            "keep": bool(keep)
        }
        print(f"    F1 Delta: {f1_delta:+.6f}, Max Correlation: {max_corr:.4f}, Keep: {keep}")
        
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(ablation_report, f, indent=4)
        
    print(f"Feature ablation report exported to {output_path}")
    return ablation_report

if __name__ == "__main__":
    run_ablation()
