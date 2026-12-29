import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from experiments.real_world_validation.benchmark_runner import load_benchmark_dataset, FEATURE_NAMES

def calculate_psi(expected, actual, num_bins=10):
    """Calculates the Population Stability Index (PSI) between expected and actual distributions."""
    expected = np.array(expected)
    actual = np.array(actual)
    
    # Handle edge cases of empty or constant values
    if len(expected) == 0 or len(actual) == 0:
        return 0.0
        
    if np.all(expected == expected[0]) and np.all(actual == actual[0]):
        return 0.0 if expected[0] == actual[0] else 1.0

    # Quantile bins based on expected (train) data
    percentiles = np.linspace(0, 100, num_bins + 1)
    bins = np.percentile(expected, percentiles)
    # Deduplicate bins if there are too many identical values (common with flags)
    bins = np.unique(bins)
    
    if len(bins) < 2:
        # If still less than 2 bins, adjust to standard min/max
        bins = np.array([min(expected.min(), actual.min()) - 1e-5, max(expected.max(), actual.max()) + 1e-5])

    # Compute histograms
    expected_counts, _ = np.histogram(expected, bins=bins)
    actual_counts, _ = np.histogram(actual, bins=bins)
    
    # Convert to fractions with small epsilon to avoid divide by zero
    expected_pct = expected_counts / len(expected)
    actual_pct = actual_counts / len(actual)
    
    epsilon = 1e-4
    expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
    actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)
    
    # Calculate PSI
    psi_value = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
    return float(psi_value)

def main():
    print("Running feature drift analysis...")
    
    # 1. Load training feature matrix (Parquet)
    parquet_path = "backend/datasets/features/master_feature_matrix.parquet"
    if not os.path.exists(parquet_path):
        print(f"Error: Training features parquet not found at {parquet_path}")
        sys.exit(1)
        
    df_train = pd.read_parquet(parquet_path)
    
    # 2. Load validation features from benchmark dataset
    dataset = load_benchmark_dataset()
    val_features = [item["features"] for item in dataset]
    df_val = pd.DataFrame(val_features)
    
    # Compute drift for each feature
    drift_records = {}
    
    for feat in FEATURE_NAMES:
        if feat not in df_train.columns or feat not in df_val.columns:
            continue
            
        train_vals = df_train[feat].dropna().values
        val_vals = df_val[feat].dropna().values
        
        train_mean = float(np.mean(train_vals))
        val_mean = float(np.mean(val_vals))
        mean_shift = val_mean - train_mean
        
        train_std = float(np.std(train_vals))
        val_std = float(np.std(val_vals))
        std_shift = val_std - train_std
        
        psi_val = calculate_psi(train_vals, val_vals, num_bins=10)
        
        # Classify drift severity
        if psi_val < 0.10:
            severity = "Low"
        elif psi_val < 0.25:
            severity = "Moderate"
        else:
            severity = "High"
            
        drift_records[feat] = {
            "feature": feat,
            "training_mean": round(train_mean, 4),
            "validation_mean": round(val_mean, 4),
            "mean_shift": round(mean_shift, 4),
            "training_std": round(train_std, 4),
            "validation_std": round(val_std, 4),
            "std_shift": round(std_shift, 4),
            "psi": round(psi_val, 4),
            "drift_severity": severity
        }
        
    # Sort by PSI descending
    sorted_drift = sorted(drift_records.values(), key=lambda x: x["psi"], reverse=True)
    
    # Save JSON report
    out_dir = "backend/experiments/real_world_validation"
    os.makedirs(out_dir, exist_ok=True)
    
    report_path = os.path.join(out_dir, "feature_drift_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(sorted_drift, f, indent=4)
        
    print(f"Exported drift report: {report_path}")
    
    # Plot feature drift chart
    top_drifting = sorted_drift[:10]  # Plot top 10
    features_labels = [d["feature"] for d in top_drifting]
    psi_values = [d["psi"] for d in top_drifting]
    
    plt.figure(figsize=(9, 5))
    bars = plt.barh(features_labels[::-1], psi_values[::-1], color="orange", edgecolor="black")
    
    # Add value labels to the end of each bar
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.02, bar.get_y() + bar.get_height()/2, f"{width:.3f}", 
                 va='center', ha='left', fontsize=9, fontweight='bold')
                 
    # Draw horizontal reference lines for PSI severity
    plt.axvline(x=0.1, color='green', linestyle='--', alpha=0.7, label='Low drift boundary (<0.1)')
    plt.axvline(x=0.25, color='red', linestyle='--', alpha=0.7, label='High drift boundary (>=0.25)')
    
    plt.xlabel("Population Stability Index (PSI)")
    plt.ylabel("Features")
    plt.title("Top 10 Drifting Features (Training vs. Live Validation)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    chart_path = os.path.join(out_dir, "feature_drift_chart.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"Generated feature drift chart: {chart_path}")
    
    # Also copy to reports assets
    storage_assets_dir = "storage/reports/assets"
    os.makedirs(storage_assets_dir, exist_ok=True)
    import shutil
    shutil.copy(chart_path, os.path.join(storage_assets_dir, "feature_drift_chart.png"))
    print("Copied feature drift chart to storage/reports/assets/")

if __name__ == "__main__":
    main()
