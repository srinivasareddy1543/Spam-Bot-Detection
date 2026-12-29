import os
import json
import pandas as pd
import numpy as np

def run_audit(data_path="backend/datasets/features/master_feature_matrix.parquet", output_path="backend/experiments/accuracy_optimization/dataset_audit.json"):
    print("Running Dataset Audit...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Master feature matrix not found at {data_path}")
        
    df = pd.read_parquet(data_path)
    
    # 1. Total samples and features
    total_samples = len(df)
    total_features = len(df.columns)
    
    # 2. Class distribution
    # target is account_type
    class_dist = {}
    if 'account_type' in df.columns:
        class_counts = df['account_type'].value_counts()
        for cls, cnt in class_counts.items():
            class_dist[str(cls)] = int(cnt)
            
    # 3. Missing values
    missing_values = int(df.isnull().sum().sum())
    missing_by_col = df.isnull().sum().to_dict()
    missing_cols = {col: int(val) for col, val in missing_by_col.items() if val > 0}
    
    # 4. Duplicate rows (excluding user_id/account_type if needed, or entire row)
    duplicate_rows = int(df.duplicated().sum())
    
    # 5. Duplicate usernames
    # user_id column stores usernames
    duplicate_usernames = 0
    if 'user_id' in df.columns:
        duplicate_usernames = int(df['user_id'].duplicated().sum())
        
    # 6. Duplicate account IDs
    # (In this schema, user_id is the primary identifier)
    duplicate_account_ids = duplicate_usernames
    
    # 7. Constant features (std == 0) and near-constant features (99% same value)
    constant_features = []
    near_constant_features = []
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        col_vals = df[col].dropna()
        if len(col_vals) == 0:
            continue
        std = col_vals.std()
        if std == 0 or np.isnan(std):
            constant_features.append(col)
        else:
            # Check if 99% values are identical
            most_freq_cnt = col_vals.value_counts().iloc[0]
            if (most_freq_cnt / len(col_vals)) >= 0.99:
                near_constant_features.append(col)
                
    # Flag issues
    issues = []
    if missing_values > 0:
        issues.append(f"Found {missing_values} missing values in columns: {list(missing_cols.keys())}")
    if duplicate_rows > 0:
        issues.append(f"Found {duplicate_rows} duplicate feature rows")
    if duplicate_usernames > 0:
        issues.append(f"Found {duplicate_usernames} duplicate usernames in training set")
    if len(constant_features) > 0:
        issues.append(f"Found constant features with std dev = 0: {constant_features}")
        
    report = {
        "total_samples": total_samples,
        "total_features": total_features,
        "class_distribution": class_dist,
        "missing_values_count": missing_values,
        "missing_values_by_column": missing_cols,
        "duplicate_rows": duplicate_rows,
        "duplicate_usernames": duplicate_usernames,
        "duplicate_account_ids": duplicate_account_ids,
        "constant_features": constant_features,
        "near_constant_features": near_constant_features,
        "flagged_issues": issues,
        "status": "WARNING" if issues else "PASS"
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    print(f"Dataset audit report exported to {output_path}")
    return report

if __name__ == "__main__":
    run_audit()
