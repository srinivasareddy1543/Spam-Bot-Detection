import os
import sys
import json
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.profile_feature_engineering import ProfileFeatureEngineer
from features.text_feature_engineering import TextFeatureEngineer
from features.temporal_feature_engineering import TemporalFeatureEngineer
from features.graph_feature_engineering import GraphFeatureEngineer
from features.feature_selector import FeatureSelector

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return json.JSONEncoder.default(self, obj)

def save_report(report_data: dict, file_path: str):
    with open(file_path, 'w') as f:
        json.dump(report_data, f, indent=4, cls=NumpyEncoder)

def plot_correlation(df: pd.DataFrame, out_path: str):
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.empty: return
    
    # Filter highly correlated features just for the plot so it's readable, or just plot all
    corr = numeric_df.corr().values
    
    plt.figure(figsize=(16, 12))
    plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
    plt.colorbar()
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def run():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cleaned_dir = os.path.join(base_dir, 'datasets', 'cleaned')
    features_dir = os.path.join(base_dir, 'datasets', 'features')
    reports_dir = os.path.join(base_dir, 'experiments', 'feature_reports')
    
    os.makedirs(features_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    
    logger.info("Loading cleaned datasets...")
    try:
        users = pd.read_parquet(os.path.join(cleaned_dir, 'clean_users.parquet'))
        tweets = pd.read_parquet(os.path.join(cleaned_dir, 'clean_tweets.parquet'))
        graph = pd.read_parquet(os.path.join(cleaned_dir, 'clean_graph.parquet'))
    except Exception as e:
        logger.error(f"Failed to load cleaned datasets: {e}")
        return

    # 1. Profile Features
    prof_eng = ProfileFeatureEngineer()
    prof_features = prof_eng.transform(users)
    prof_features.to_parquet(os.path.join(features_dir, 'profile_feature_matrix.parquet'), index=False)
    
    # 2. Text Features
    text_eng = TextFeatureEngineer()
    text_features = text_eng.transform(tweets)
    text_features.to_parquet(os.path.join(features_dir, 'text_feature_matrix.parquet'), index=False)
    
    # 3. Temporal Features
    temp_eng = TemporalFeatureEngineer()
    temp_features = temp_eng.transform(tweets)
    temp_features.to_parquet(os.path.join(features_dir, 'temporal_feature_matrix.parquet'), index=False)
    
    # 4. Graph Features
    graph_eng = GraphFeatureEngineer()
    graph_features = graph_eng.transform(graph, users)
    graph_features.to_parquet(os.path.join(features_dir, 'graph_feature_matrix.parquet'), index=False)
    
    # Merge all features
    logger.info("Merging feature matrices...")
    master = prof_features
    if not text_features.empty:
        master = master.merge(text_features, on='user_id', how='left')
    if not temp_features.empty:
        master = master.merge(temp_features, on='user_id', how='left')
    if not graph_features.empty:
        master = master.merge(graph_features, on='user_id', how='left')
        
    # Fill NAs introduced by left joins (e.g. users with no tweets)
    # Most metrics are ratios or counts, safe to fill with 0
    num_cols = master.select_dtypes(include=[np.number]).columns
    master[num_cols] = master[num_cols].fillna(0)
    
    # 5. Validation & Correlation
    selector = FeatureSelector()
    val_report = selector.validate_features(master)
    
    # Drop constants
    if val_report.get('constants'):
        master = master.drop(columns=val_report['constants'])
        
    # Drop highly correlated (>0.98)
    master = selector.remove_highly_correlated(master, threshold=0.98)
    
    # 6. Preliminary Ranking
    if 'account_type' in master.columns:
        # Convert target to numeric for ranking
        y = master['account_type'].astype('category').cat.codes
        X = master.drop(columns=['user_id', 'account_type'])
        selector.rank_features(X, y)
        
    # 7. Exports
    plot_correlation(master, os.path.join(reports_dir, 'correlation_matrix.png'))
    save_report(selector.get_report(), os.path.join(reports_dir, 'feature_validation_report.json'))
    
    logger.info("Exporting master feature matrix...")
    master.to_parquet(os.path.join(features_dir, 'master_feature_matrix.parquet'), index=False)
    
    logger.info("Phase 4 Feature Engineering Completed Successfully.")
    
if __name__ == "__main__":
    run()
