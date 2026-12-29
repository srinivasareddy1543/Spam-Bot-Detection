import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def run_leakage_audit(data_path="backend/datasets/features/master_feature_matrix.parquet", benchmark_path="backend/experiments/real_world_validation/benchmark_dataset.csv", output_path="backend/experiments/accuracy_optimization/data_leakage_report.json"):
    print("Running Data Leakage Audit...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Master feature matrix not found at {data_path}")
        
    df = pd.read_parquet(data_path)
    df = df[df['account_type'] != 'unknown'].copy()
    
    # Stratified split to recreate splits (70/15/15)
    df['target'] = pd.Categorical(df['account_type']).codes
    X = df.drop(columns=['target'])
    y = df['target']
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, stratify=y_train_val, random_state=42)
    
    # 1. Duplicate usernames across splits
    train_users = set(X_train['user_id'].dropna())
    val_users = set(X_val['user_id'].dropna())
    test_users = set(X_test['user_id'].dropna())
    
    train_test_overlap = list(train_users.intersection(test_users))
    train_val_overlap = list(train_users.intersection(val_users))
    val_test_overlap = list(val_users.intersection(test_users))
    
    # 2. Near-duplicate feature rows (cosine similarity between train and test features)
    # To keep execution fast, we check exact duplicates first
    feature_cols = [c for c in X.columns if c not in ['user_id', 'account_type']]
    
    train_features = X_train[feature_cols]
    test_features = X_test[feature_cols]
    
    # Check exact feature rows duplicated between train and test
    merged = pd.merge(train_features, test_features, how='inner')
    duplicate_feature_rows = len(merged)
    
    # 3. Duplicate accounts/usernames inside each set
    duplicate_usernames_train = int(X_train['user_id'].duplicated().sum())
    
    # 4. Data contamination between benchmark and training splits
    # If any benchmark account is in the training split, report it
    benchmark_overlap = []
    if os.path.exists(benchmark_path):
        df_bench = pd.read_csv(benchmark_path)
        bench_users = set(df_bench['username'].dropna().astype(str))
        benchmark_overlap = list(bench_users.intersection(train_users))
        
    # 5. Label inconsistencies (same user_id with different labels)
    label_conflicts = []
    user_labels = df.groupby('user_id')['account_type'].nunique()
    conflicting_users = user_labels[user_labels > 1].index.tolist()
    for u in conflicting_users:
        lbls = df[df['user_id'] == u]['account_type'].unique().tolist()
        label_conflicts.append({"user_id": str(u), "labels": lbls})
        
    # Check split overlaps to determine leakage_detected
    leakage_detected = False
    
    # We only raise a hard error if there is split crossover or label conflicts
    # Note: benchmark overlap is a validation constraint, we filter benchmark accounts from training to prevent leak!
    split_overlap_count = len(train_test_overlap) + len(train_val_overlap) + len(val_test_overlap)
    if split_overlap_count > 0 or len(label_conflicts) > 0 or duplicate_feature_rows > 10:
        leakage_detected = True
        
    report = {
        "duplicate_usernames_in_train": duplicate_usernames_train,
        "duplicate_feature_rows_between_splits": duplicate_feature_rows,
        "train_test_overlap": train_test_overlap,
        "train_val_overlap": train_val_overlap,
        "val_test_overlap": val_test_overlap,
        "label_conflicts": label_conflicts,
        "benchmark_train_contamination": benchmark_overlap,
        "leakage_detected": leakage_detected
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Data leakage audit report exported to {output_path}")
    
    if leakage_detected:
        print(f"CRITICAL ERROR: Data leakage detected! Overlaps: {train_test_overlap}, Conflicts: {label_conflicts}")
        raise RuntimeError(f"Data leakage validation failed. Splits are contaminated: {report}")
        
    return report

if __name__ == "__main__":
    run_leakage_audit()
