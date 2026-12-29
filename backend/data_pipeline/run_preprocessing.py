import os
import sys
import json
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.preprocessors.profile_preprocessor import ProfilePreprocessor
from data_pipeline.preprocessors.text_preprocessor import TextPreprocessor
from data_pipeline.preprocessors.graph_preprocessor import GraphPreprocessor
from data_pipeline.preprocessors.normalization import Normalizer
from data_pipeline.preprocessors.balancing import BalancingAnalyzer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def plot_distributions(df: pd.DataFrame, eda_dir: str):
    """Generates feature histograms and skewness plots."""
    os.makedirs(eda_dir, exist_ok=True)
    
    numeric_cols = ["followers_count", "friends_count", "statuses_count", "favourites_count"]
    
    # Pre-normalization histograms
    for col in numeric_cols:
        if col in df.columns:
            plt.figure(figsize=(8, 5))
            df[col].hist(bins=50, color='coral', edgecolor='black')
            plt.title(f'{col} Distribution (Pre-Norm)')
            plt.xlabel(col)
            plt.ylabel('Frequency')
            plt.yscale('log')
            plt.tight_layout()
            plt.savefig(os.path.join(eda_dir, f'{col}_dist.png'))
            plt.close()
            
    # Post-normalization (scaled) histograms
    scaled_cols = [c for c in df.columns if c.endswith('_scaled')]
    for col in scaled_cols:
        plt.figure(figsize=(8, 5))
        df[col].hist(bins=50, color='lightgreen', edgecolor='black')
        plt.title(f'{col} Distribution (Post-Norm)')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(os.path.join(eda_dir, f'{col}_dist.png'))
        plt.close()

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                            np.int16, np.int32, np.int64, np.uint8,
                            np.uint16, np.uint32, np.uint64)):
            return int(obj)
        elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

def save_report(report_data: dict, file_path: str):
    with open(file_path, 'w') as f:
        json.dump(report_data, f, indent=4, cls=NumpyEncoder)

def run():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    processed_dir = os.path.join(base_dir, 'datasets', 'processed')
    cleaned_dir = os.path.join(base_dir, 'datasets', 'cleaned')
    reports_dir = os.path.join(base_dir, 'experiments', 'preprocessing_reports')
    eda_dir = os.path.join(base_dir, 'experiments', 'preprocessing_eda')
    
    os.makedirs(cleaned_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(eda_dir, exist_ok=True)
    
    logger.info("Loading processed datasets...")
    try:
        users_df = pd.read_parquet(os.path.join(processed_dir, 'master_users.parquet'))
        tweets_df = pd.read_parquet(os.path.join(processed_dir, 'master_tweets.parquet'))
        graph_df = pd.read_parquet(os.path.join(processed_dir, 'master_graph.parquet'))
    except Exception as e:
        logger.error(f"Failed to load processed datasets. Ensure Phase 2 is complete. Error: {e}")
        return
        
    # 1. Profile Preprocessing
    prof_prep = ProfilePreprocessor()
    clean_users = prof_prep.clean(users_df)
    
    # 2. Normalization
    norm = Normalizer()
    numeric_cols = ["followers_count", "friends_count", "statuses_count", "favourites_count"]
    clean_users = norm.transform(clean_users, numeric_cols)
    
    # 3. Class Balancing Analysis
    bal = BalancingAnalyzer()
    bal.analyze(clean_users)
    
    # 4. Text Preprocessing
    text_prep = TextPreprocessor()
    clean_tweets = text_prep.clean(tweets_df)
    
    # 5. Graph Preprocessing
    graph_prep = GraphPreprocessor()
    clean_graph = graph_prep.clean(graph_df)
    
    # 6. Generate Reports
    save_report(prof_prep.get_report(), os.path.join(reports_dir, "profile_cleaning_report.json"))
    save_report(norm.get_report(), os.path.join(reports_dir, "normalization_report.json"))
    save_report(bal.get_report(), os.path.join(reports_dir, "class_balance_report.json"))
    save_report(text_prep.get_report(), os.path.join(reports_dir, "text_cleaning_report.json"))
    save_report(graph_prep.get_report(), os.path.join(reports_dir, "graph_cleaning_report.json"))
    
    # 7. Visual Analysis
    plot_distributions(clean_users, eda_dir)
    
    # 8. Export Cleaned Datasets
    logger.info("Exporting cleaned datasets to Parquet...")
    clean_users.to_parquet(os.path.join(cleaned_dir, 'clean_users.parquet'), index=False)
    clean_tweets.to_parquet(os.path.join(cleaned_dir, 'clean_tweets.parquet'), index=False)
    clean_graph.to_parquet(os.path.join(cleaned_dir, 'clean_graph.parquet'), index=False)
    
    logger.info("Phase 3 Preprocessing Pipeline Completed Successfully.")

if __name__ == "__main__":
    run()
