import os
import json
import pandas as pd

def run_benchmark_validation(csv_path="backend/experiments/real_world_validation/benchmark_dataset.csv", output_path="backend/experiments/accuracy_optimization/benchmark_quality_report.json"):
    print("Running Benchmark Validation...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Benchmark dataset not found at {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    # 1. Category balance
    cat_counts = df['category'].value_counts().to_dict()
    
    # 2. Duplicate accounts
    duplicate_usernames = int(df['username'].duplicated().sum())
    
    # 3. Label correctness
    valid_labels = {"genuine_user", "fake_follower", "social_spambot", "traditional_spambot"}
    invalid_labels = [lbl for lbl in df['expected_label'].unique() if lbl not in valid_labels]
    
    # Check details by loading benchmark profiles
    from experiments.real_world_validation.benchmark_runner import load_benchmark_dataset
    dataset = load_benchmark_dataset()
    
    unrealistic_followers = []
    unrealistic_engagement = []
    
    for item in dataset:
        username = item["username"]
        prof = item["profile"]
        feats = item["features"]
        
        followers = prof.get("followers_count", 0)
        # Follower range checks based on category
        category = item["category"]
        
        if followers < 0:
            unrealistic_followers.append(f"{username} has negative followers: {followers}")
            
        engagement = feats.get("engagement_ratio", 0.0)
        if engagement < 0:
            unrealistic_engagement.append(f"{username} has negative engagement: {engagement}")
            
    issues = []
    if duplicate_usernames > 0:
        issues.append(f"Found {duplicate_usernames} duplicate accounts in benchmark set")
    if invalid_labels:
        issues.append(f"Found invalid expected labels in benchmark: {invalid_labels}")
    if unrealistic_followers:
        issues.append(f"Found accounts with unrealistic follower count: {len(unrealistic_followers)}")
    if unrealistic_engagement:
        issues.append(f"Found accounts with unrealistic engagement ratio: {len(unrealistic_engagement)}")
        
    # Check if category counts are balanced (approx 50 each)
    for cat, count in cat_counts.items():
        if count != 50:
            issues.append(f"Category '{cat}' is not balanced. Expected 50, found {count}")
            
    success = len(issues) == 0
    
    report = {
        "success": success,
        "total_records": len(df),
        "category_counts": cat_counts,
        "duplicate_accounts": duplicate_usernames,
        "invalid_labels": invalid_labels,
        "unrealistic_followers_count": len(unrealistic_followers),
        "unrealistic_engagement_count": len(unrealistic_engagement),
        "flagged_issues": issues,
        "status": "PASS" if success else "FAIL"
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Benchmark validation report exported to {output_path}")
    return report

if __name__ == "__main__":
    run_benchmark_validation()
