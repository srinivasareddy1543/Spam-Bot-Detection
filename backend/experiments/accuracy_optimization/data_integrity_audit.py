import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def run_integrity_audit(
    data_path="backend/datasets/features/master_feature_matrix.parquet",
    output_path="backend/experiments/accuracy_optimization/data_integrity_report.json"
):
    print("Running Dataset Integrity Audit...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Master feature matrix not found at {data_path}")
        
    df = pd.read_parquet(data_path)
    
    # 1. Basic Stats & Columns
    # In this dataset user_id is the unique account identifier (both account ID and username)
    duplicate_rows = int(df.duplicated().sum())
    duplicate_usernames = int(df['user_id'].duplicated().sum())
    duplicate_account_ids = duplicate_usernames
    
    # Missing labels (where account_type is null or blank)
    missing_labels = int(df['account_type'].isnull().sum() + (df['account_type'] == '').sum())
    
    # Label inconsistencies (same user_id with multiple different labels)
    label_conflicts = []
    user_labels = df.groupby('user_id')['account_type'].nunique()
    conflicting_users = user_labels[user_labels > 1].index.tolist()
    for u in conflicting_users:
        lbls = df[df['user_id'] == u]['account_type'].unique().tolist()
        label_conflicts.append({"user_id": str(u), "labels": lbls})
        
    # Class imbalance
    class_counts = df['account_type'].value_counts()
    class_imbalance = {str(k): int(v) for k, v in class_counts.items()}
    class_pct = {str(k): float(v / len(df)) for k, v in class_counts.items()}
    
    # Replicate stratified 70/15/15 splits (excluding 'unknown' category as done in train)
    df_clean = df[df['account_type'] != 'unknown'].copy()
    df_clean['target'] = pd.Categorical(df_clean['account_type']).codes
    X = df_clean.drop(columns=['target'])
    y = df_clean['target']
    
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, stratify=y_train_val, random_state=42)
    
    train_users = set(X_train['user_id'].dropna().astype(str))
    val_users = set(X_val['user_id'].dropna().astype(str))
    test_users = set(X_test['user_id'].dropna().astype(str))
    
    train_test_overlap = list(train_users.intersection(test_users))
    val_test_overlap = list(val_users.intersection(test_users))
    train_val_overlap = list(train_users.intersection(val_users))
    
    leakage_detected = len(train_test_overlap) > 0 or len(val_test_overlap) > 0 or len(train_val_overlap) > 0
    
    report = {
        "duplicate_rows": duplicate_rows,
        "duplicate_usernames": duplicate_usernames,
        "duplicate_account_ids": duplicate_account_ids,
        "missing_labels": missing_labels,
        "label_inconsistencies": label_conflicts,
        "class_imbalance": class_imbalance,
        "class_percentages": class_pct,
        "train_test_leakage_count": len(train_test_overlap),
        "validation_test_leakage_count": len(val_test_overlap),
        "train_validation_leakage_count": len(train_val_overlap),
        "train_test_leakage": train_test_overlap,
        "validation_test_leakage": val_test_overlap,
        "train_val_leakage": train_val_overlap,
        "leakage_detected": leakage_detected
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Dataset integrity report exported to {output_path}")
    
    if leakage_detected:
        print("CRITICAL ERROR: Data leakage detected between splits!")
        raise RuntimeError(f"Data leakage detected! Splits must be strictly separate. Report: {report}")
        
    return report

if __name__ == "__main__":
    run_integrity_audit()
