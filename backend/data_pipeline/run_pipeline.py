import os
import sys
import yaml
import logging
import pandas as pd
import matplotlib.pyplot as plt

# Ensure we can import from backend
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_pipeline.loaders.unified_loader import UnifiedLoader
from data_pipeline.validators.schema_validator import DatasetValidator
from data_pipeline.leakage_checks.leakage_detector import LeakageDetector

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def generate_eda(users_df: pd.DataFrame, tweets_df: pd.DataFrame, config: dict):
    """Generates basic EDA plots and saves them."""
    eda_dir = config['reports']['eda_dir']
    os.makedirs(eda_dir, exist_ok=True)
    
    logger.info("Generating EDA Plots...")
    
    # 1. Class Distribution Plot
    if not users_df.empty:
        plt.figure(figsize=(10, 6))
        users_df['account_type'].value_counts().plot(kind='bar', color='skyblue')
        plt.title('Class Distribution')
        plt.xlabel('Account Type')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig(os.path.join(eda_dir, 'class_distribution.png'))
        plt.close()
        
    logger.info(f"EDA Plots saved to {eda_dir}")

def generate_statistics(users_df: pd.DataFrame, tweets_df: pd.DataFrame, config: dict):
    """Generates dataset statistics report."""
    reports_dir = config['reports']['dataset_reports_dir']
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "dataset_statistics.txt")
    
    logger.info("Generating Dataset Statistics...")
    
    with open(report_path, "w") as f:
        f.write("=== DATASET STATISTICS REPORT ===\n\n")
        f.write(f"Total Users: {len(users_df)}\n")
        f.write(f"Total Tweets: {len(tweets_df)}\n\n")
        
        f.write("--- Class Distribution ---\n")
        if not users_df.empty:
            for cls, count in users_df['account_type'].value_counts().items():
                f.write(f"{cls}: {count}\n")
        
        f.write("\n--- Missing Values (Users) ---\n")
        if not users_df.empty:
            missing = users_df.isnull().sum()
            for col, count in missing.items():
                if count > 0:
                    f.write(f"{col}: {count} missing\n")
                    
    logger.info(f"Statistics report saved to {report_path}")

def run():
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "dataset_config.yaml")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
        
    # 1. Load Data
    loader = UnifiedLoader(config_path)
    users_df, tweets_df, graph_df = loader.load_all()
    
    # 2. Prevent Data Leakage
    users_df, tweets_df = LeakageDetector.remove_duplicates(users_df, tweets_df)
    
    # 3. Validate
    is_valid = DatasetValidator.validate(users_df, tweets_df, graph_df)
    if not is_valid:
        logger.error("Pipeline stopped due to validation failure.")
        return
        
    # 4. Generate Stats and EDA
    generate_statistics(users_df, tweets_df, config)
    generate_eda(users_df, tweets_df, config)
    
    # 5. Export to Parquet
    out_dir = config['processed']['output_dir']
    os.makedirs(out_dir, exist_ok=True)
    
    logger.info("Exporting data to Parquet format...")
    
    # We must ensure all columns are correct types for parquet. 
    # Strings can be problematic if mixed with None/NaN, but pandas 2.0+ handles it fairly well.
    # Convert object types to strings for safety
    if not users_df.empty:
        users_df = users_df.astype(str)
        users_df.to_parquet(os.path.join(out_dir, config['processed']['users_file']), index=False)
    if not tweets_df.empty:
        tweets_df = tweets_df.astype(str)
        tweets_df.to_parquet(os.path.join(out_dir, config['processed']['tweets_file']), index=False)
    if not graph_df.empty:
        graph_df = graph_df.astype(str)
        graph_df.to_parquet(os.path.join(out_dir, config['processed']['graph_file']), index=False)
        
    logger.info("Data Pipeline Completed Successfully.")

if __name__ == "__main__":
    run()
