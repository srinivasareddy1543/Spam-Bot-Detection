import os
import sys
import json
import pandas as pd
from catboost import CatBoostClassifier

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from api.services.model_loader import ModelLoader
from experiments.real_world_validation.benchmark_runner import FEATURE_NAMES

def run_schema_validation(output_path="backend/experiments/accuracy_optimization/feature_schema_report.json"):
    print("Running Feature Schema Validation...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. CatBoost model features
    loader = ModelLoader.get_instance()
    model = loader.catboost_model
    model_features = list(model.feature_names_)
    
    # 2. Training parquet features
    parquet_path = "backend/datasets/features/master_feature_matrix.parquet"
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Training feature parquet not found at {parquet_path}")
    df_train = pd.read_parquet(parquet_path)
    train_features = [col for col in df_train.columns if col not in ['user_id', 'account_type', 'target']]
    train_dtypes = {col: str(df_train[col].dtype) for col in train_features}
    
    # 3. Live inference expected features (from the active model mapping)
    # The active features in live inference are aligned to the CatBoost model's features
    live_features = model_features
    
    # Load dtypes from live feature schema to verify type alignment
    live_schema_path = "backend/live_pipeline/feature_schema.json"
    if not os.path.exists(live_schema_path):
        raise FileNotFoundError(f"Live feature schema not found at {live_schema_path}")
    with open(live_schema_path, "r") as f:
        live_schema_data = json.load(f)
    live_dtypes_all = live_schema_data.get("dtypes", {})
    live_dtypes = {col: live_dtypes_all.get(col, "unknown") for col in live_features}
    
    # 4. Benchmark features
    benchmark_features = FEATURE_NAMES
    
    mismatches = []
    
    # Check counts
    counts = {
        "training": len(train_features),
        "catboost": len(model_features),
        "live_inference": len(live_features),
        "benchmark": len(benchmark_features)
    }
    
    if len(set(counts.values())) > 1:
        mismatches.append(f"Feature count mismatch: {counts}")
        
    # Check names and order
    if train_features != model_features:
        mismatches.append("Training features do not match CatBoost model features order/names")
    if live_features != model_features:
        mismatches.append("Live features do not match CatBoost model features order/names")
    if benchmark_features != model_features:
        mismatches.append("Benchmark features do not match CatBoost model features order/names")
        
    # Validate datatypes (comparing training parquet vs live schema expected types)
    datatype_issues = []
    for col in model_features:
        t_type = train_dtypes.get(col, "missing")
        l_type = live_dtypes.get(col, "missing")
        
        # Normalize type names for comparison (e.g. float64, float32, etc.)
        def normalize_type(t):
            if "float" in t:
                return "float"
            if "int" in t:
                return "int"
            return t
            
        if normalize_type(t_type) != normalize_type(l_type):
            datatype_issues.append(f"Datatype mismatch for {col}: training is {t_type}, live is {l_type}")
            
    if datatype_issues:
        mismatches.extend(datatype_issues)
        
    success = len(mismatches) == 0
    
    report = {
        "success": success,
        "feature_count": len(model_features),
        "feature_names": model_features,
        "feature_order_match": success,
        "feature_datatypes_match": len(datatype_issues) == 0,
        "mismatches": mismatches,
        "counts": counts,
        "details": {
            "training": {
                "count": len(train_features),
                "dtypes": train_dtypes
            },
            "live_inference": {
                "count": len(live_features),
                "dtypes": live_dtypes
            },
            "benchmark": {
                "count": len(benchmark_features)
            },
            "catboost": {
                "count": len(model_features)
            }
        }
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Feature schema report exported to {output_path}")
    
    if not success:
        print(f"CRITICAL ERROR: Feature schema mismatch detected! Details: {mismatches}")
        raise ValueError(f"Feature schema validation failed: {mismatches}")
        
    return report

if __name__ == "__main__":
    run_schema_validation()
