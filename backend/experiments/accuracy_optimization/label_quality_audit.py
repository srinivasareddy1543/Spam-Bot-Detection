import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

def run_label_quality_audit(
    data_path="backend/datasets/features/master_feature_matrix.parquet",
    output_path="backend/experiments/accuracy_optimization/label_quality_report.json"
):
    print("Running Label Quality Audit...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Master feature matrix not found at {data_path}")
        
    df = pd.read_parquet(data_path)
    df_clean = df[df['account_type'] != 'unknown'].copy()
    
    # Stratified K-Fold cross validation
    X = df_clean.drop(columns=['user_id', 'account_type'])
    y_labels = df_clean['account_type'].copy()
    
    # Convert labels to codes
    y = pd.Categorical(y_labels).codes
    class_names = pd.Categorical(y_labels).categories.tolist()
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(df_clean), len(class_names)))
    
    # Train simple random forest to get out of fold probas
    for train_idx, val_idx in skf.split(X, y):
        # Using 50 trees for speed
        rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        rf.fit(X.iloc[train_idx], y[train_idx])
        oof_probs[val_idx] = rf.predict_proba(X.iloc[val_idx])
        
    # Get probability assigned to the true label
    true_class_probs = oof_probs[np.arange(len(df_clean)), y]
    
    # Flag as suspected incorrect if probability of true label is < 0.15
    suspected_incorrect = true_class_probs < 0.15
    
    # Select 200 random samples reproducibly
    np.random.seed(42)
    sample_indices = np.random.choice(len(df_clean), size=200, replace=False)
    
    sampled_accounts = []
    suspected_count = 0
    
    for idx in sample_indices:
        user_id = str(df_clean.iloc[idx]['user_id'])
        true_label = str(df_clean.iloc[idx]['account_type'])
        prob_true = float(true_class_probs[idx])
        is_suspected = bool(suspected_incorrect[idx])
        
        probs_dict = {class_names[c]: float(oof_probs[idx, c]) for c in range(len(class_names))}
        
        if is_suspected:
            suspected_count += 1
            
        sampled_accounts.append({
            "user_id": user_id,
            "true_label": true_label,
            "true_label_probability": prob_true,
            "probabilities": probs_dict,
            "suspected_incorrect": is_suspected
        })
        
    estimated_noise_rate = float(suspected_count / 200.0)
    
    report = {
        "total_sampled": 200,
        "suspected_incorrect_count": suspected_count,
        "estimated_label_noise_pct": estimated_noise_rate * 100,
        "noise_threshold_pct": 5.0,
        "label_noise_exceeded": (estimated_noise_rate * 100) > 5.0,
        "sampled_accounts": sampled_accounts
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Label quality report exported to {output_path}. Estimated noise: {report['estimated_label_noise_pct']}%")
    
    if report["label_noise_exceeded"]:
        print(f"CRITICAL ERROR: Label noise {report['estimated_label_noise_pct']}% exceeds 5% limit!")
        raise RuntimeError(f"Label quality audit failed: noise exceeds 5%. Report: {report}")
        
    return report

if __name__ == "__main__":
    run_label_quality_audit()
