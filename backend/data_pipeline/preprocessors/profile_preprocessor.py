import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class ProfilePreprocessor:
    """Preprocesses user profiles: missing values, datatypes, counts validation, outlier clipping."""
    
    NUMERIC_COLS = ["followers_count", "friends_count", "statuses_count", "favourites_count"]
    
    def __init__(self):
        self.stats = {}
    
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting Profile Preprocessing...")
        df = df.copy()
        
        # 1. Type casting and invalid handling
        for col in self.NUMERIC_COLS:
            if col in df.columns:
                # Coerce to numeric, errors to NaN
                df[col] = pd.to_numeric(df[col], errors='coerce')
                # Clip negative values to 0
                df.loc[df[col] < 0, col] = 0
                
        # 2. Advanced Null Handling (Median imputation for counts)
        self.stats['nulls_before'] = df[self.NUMERIC_COLS].isnull().sum().to_dict()
        for col in self.NUMERIC_COLS:
            if col in df.columns:
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                df[col] = df[col].fillna(median_val)
                
        # Text placeholders
        text_cols = ["description", "name", "screen_name"]
        for col in text_cols:
            if col in df.columns:
                df[col] = df[col].fillna("")
                
        # Verified flag
        if 'verified' in df.columns:
            df['verified'] = df['verified'].fillna(False).astype(bool)
            
        # 3. Outlier Analysis and Clipping (Percentile clipping)
        # We don't remove outliers aggressively, just clip them to the 99th percentile
        self.stats['outlier_thresholds'] = {}
        for col in self.NUMERIC_COLS:
            if col in df.columns:
                p99 = df[col].quantile(0.99)
                if pd.notna(p99) and p99 > 0:
                    outliers_count = (df[col] > p99).sum()
                    self.stats['outlier_thresholds'][col] = {'p99': p99, 'clipped_count': int(outliers_count)}
                    df[col] = df[col].clip(upper=p99)
                    
        logger.info("Profile Preprocessing Completed.")
        return df

    def get_report(self) -> dict:
        return self.stats
