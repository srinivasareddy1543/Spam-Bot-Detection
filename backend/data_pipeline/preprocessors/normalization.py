import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import logging

logger = logging.getLogger(__name__)

class Normalizer:
    """Applies log transformations and RobustScaling to skewed numerical features."""
    
    def __init__(self):
        self.scaler = RobustScaler()
        self.stats = {}
        
    def transform(self, df: pd.DataFrame, numeric_cols: list) -> pd.DataFrame:
        logger.info("Starting Normalization...")
        df = df.copy()
        
        # 1. Log Transform for highly skewed features
        # Typically followers_count, friends_count, statuses_count are log-normal
        log_cols = [col for col in numeric_cols if "count" in col]
        
        for col in log_cols:
            if col in df.columns:
                # Add 1 to avoid log(0)
                df[f'{col}_log'] = np.log1p(df[col].astype(float))
                
        # 2. Robust Scaling
        # We scale the log-transformed versions and any other numeric columns
        cols_to_scale = [f'{col}_log' for col in log_cols if f'{col}_log' in df.columns]
        
        if cols_to_scale:
            scaled_features = self.scaler.fit_transform(df[cols_to_scale])
            for i, col in enumerate(cols_to_scale):
                df[f'{col}_scaled'] = scaled_features[:, i]
                
            self.stats['scaled_columns'] = cols_to_scale
            
        logger.info("Normalization Completed.")
        return df

    def get_report(self) -> dict:
        return self.stats
