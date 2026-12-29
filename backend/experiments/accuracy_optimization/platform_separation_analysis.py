import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from catboost import CatBoostClassifier

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from api.services.model_loader import ModelLoader
from experiments.real_world_validation.benchmark_runner import load_benchmark_dataset

def compute_metrics(y_true, y_pred):
    accuracy = float(accuracy_score(y_true, y_pred))
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    return {
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1)
    }

def run_platform_analysis(output_path="backend/experiments/accuracy_optimization/platform_analysis.json"):
    print("Running Platform Separation Analysis...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. Load benchmark dataset
    dataset = load_benchmark_dataset()
    
    # Convert benchmark data to a DataFrame for easier processing
    rows = []
    for item in dataset:
        row = {
            "username": item["username"],
            "platform": item["platform"].lower(),
            "category": item["category"],
            "expected_label": item["expected_label"],
            "label_code": 0 if item["expected_label"] == "genuine_user" else (1 if item["expected_label"] == "fake_follower" else (2 if item["expected_label"] == "social_spambot" else 3))
        }
        # Add features
        for f, val in item["features"].items():
            row[f] = float(val)
        rows.append(row)
        
    df = pd.DataFrame(rows)
    
    # 2. Evaluate existing model on Twitter, Instagram, and Combined
    loader = ModelLoader.get_instance()
    model = loader.catboost_model
    feature_names = model.feature_names_
    
    # Predict using existing model
    df_features = df[feature_names]
    existing_preds = model.predict(df_features).flatten()
    
    df['existing_pred'] = existing_preds
    
    # Filter datasets
    df_twitter = df[df['platform'] == 'twitter'].copy()
    df_instagram = df[df['platform'] == 'instagram'].copy()
    
    metrics_existing_twitter = compute_metrics(df_twitter['label_code'], df_twitter['existing_pred'])
    metrics_existing_instagram = compute_metrics(df_instagram['label_code'], df_instagram['existing_pred'])
    metrics_existing_combined = compute_metrics(df['label_code'], df['existing_pred'])
    
    # 3. Stratified cross-validation to compare Separate vs Combined models
    # We do a 5-fold cross-validation on the benchmark dataset features to see if training separate models outperforms a combined model
    
    def cv_evaluate(df_subset, features):
        if len(df_subset) < 10 or len(np.unique(df_subset['label_code'].values)) < 2:
            print(f"Skipping CV training: subset has {len(df_subset)} samples and {df_subset['label_code'].nunique()} unique classes.")
            from sklearn.dummy import DummyClassifier
            X_sub = df_subset[features]
            y_sub = df_subset['label_code'].values
            dummy = DummyClassifier(strategy="most_frequent")
            dummy.fit(X_sub, y_sub)
            preds = dummy.predict(X_sub)
            return compute_metrics(y_sub, preds)
            
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_preds = np.zeros(len(df_subset))
        
        X_sub = df_subset[features]
        y_sub = df_subset['label_code'].values
        
        for train_idx, val_idx in skf.split(X_sub, y_sub):
            cb = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.1, random_seed=42, verbose=0)
            cb.fit(X_sub.iloc[train_idx], y_sub[train_idx])
            oof_preds[val_idx] = cb.predict(X_sub.iloc[val_idx]).flatten()
            
        return compute_metrics(y_sub, oof_preds)
        
    # Separate Twitter CV
    cv_twitter = cv_evaluate(df_twitter, feature_names)
    
    # Separate Instagram CV
    cv_instagram = cv_evaluate(df_instagram, feature_names)
    
    # Combined model CV
    skf_comb = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds_comb = np.zeros(len(df))
    X_comb = df[feature_names]
    y_comb = df['label_code'].values
    
    for train_idx, val_idx in skf_comb.split(X_comb, y_comb):
        cb = CatBoostClassifier(iterations=100, depth=4, learning_rate=0.1, random_seed=42, verbose=0)
        cb.fit(X_comb.iloc[train_idx], y_comb[train_idx])
        oof_preds_comb[val_idx] = cb.predict(X_comb.iloc[val_idx]).flatten()
        
    df['combined_cv_pred'] = oof_preds_comb
    df_twitter_comb = df[df['platform'] == 'twitter']
    df_instagram_comb = df[df['platform'] == 'instagram']
    
    cv_combined_twitter_subset = compute_metrics(df_twitter_comb['label_code'], df_twitter_comb['combined_cv_pred'])
    cv_combined_instagram_subset = compute_metrics(df_instagram_comb['label_code'], df_instagram_comb['combined_cv_pred'])
    
    # Check if separate models outperform the combined model
    # We compare Twitter CV vs Combined model on Twitter subset, and Instagram CV vs Combined model on Instagram subset
    separate_outperforms_combined = (
        (cv_twitter["f1"] > cv_combined_twitter_subset["f1"]) or
        (cv_instagram["f1"] > cv_combined_instagram_subset["f1"])
    )
    
    recommendation = (
        "Separate models are recommended because platform-specific classifiers trained independently show "
        "better macro F1-scores on their respective subsets compared to a single combined model."
        if separate_outperforms_combined else
        "A combined model is recommended because it leverages cross-platform features effectively and performs "
        "comparably or better than separate models."
    )
    
    report = {
        "existing_model_evaluation": {
            "twitter_only": metrics_existing_twitter,
            "instagram_only": metrics_existing_instagram,
            "combined": metrics_existing_combined
        },
        "cross_validation_separate_vs_combined": {
            "separate_models": {
                "twitter": cv_twitter,
                "instagram": cv_instagram
            },
            "combined_model": {
                "twitter_subset": cv_combined_twitter_subset,
                "instagram_subset": cv_combined_instagram_subset
            }
        },
        "separate_outperforms_combined": bool(separate_outperforms_combined),
        "recommendation": recommendation
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Platform analysis report exported to {output_path}")
    return report

if __name__ == "__main__":
    run_platform_analysis()
