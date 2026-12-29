import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

class TemporalFeatureEngineer:
    """Generates temporal behavior features from tweets."""
    
    def __init__(self):
        self.stats = {}
        
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting Temporal Feature Engineering...")
        
        # We need created_at and user_id
        if 'created_at' not in df.columns or 'user_id' not in df.columns:
            logger.error("Missing required columns for temporal features.")
            return pd.DataFrame()
            
        # Parse dates
        logger.info("Parsing dates...")
        dates = pd.to_datetime(df['created_at'], errors='coerce', utc=True)
        
        valid_mask = dates.notna()
        temp_df = pd.DataFrame({
            'user_id': df.loc[valid_mask, 'user_id'],
            'date': dates[valid_mask]
        })
        
        if temp_df.empty:
            return pd.DataFrame()
            
        # Sort by user and date
        logger.info("Sorting and diffing dates...")
        temp_df = temp_df.sort_values(by=['user_id', 'date'])
        
        # Calculate intervals in seconds
        temp_df['interval'] = temp_df.groupby('user_id')['date'].diff().dt.total_seconds()
        
        # Calculate nighttime activity (proxy: 10 PM to 4 AM UTC)
        # Without true timezones, UTC is a proxy, or we just measure 'off-hours'
        temp_df['hour'] = temp_df['date'].dt.hour
        temp_df['is_night'] = ((temp_df['hour'] >= 22) | (temp_df['hour'] <= 4)).astype(int)
        
        # Burst posting: intervals < 60 seconds
        temp_df['is_burst'] = (temp_df['interval'] < 60).astype(int)
        
        # Aggregate to user level
        logger.info("Aggregating temporal features...")
        agg_funcs = {
            'interval': ['mean', 'std'],
            'is_night': 'mean',
            'is_burst': 'mean',
            'date': 'count'
        }
        
        user_features = temp_df.groupby('user_id').agg(agg_funcs)
        user_features.columns = ['posting_interval_mean', 'posting_interval_std', 'nighttime_activity_ratio', 'burst_posting_score', 'total_tweets']
        user_features = user_features.reset_index()
        
        # Fill missing stds with 0
        user_features['posting_interval_std'] = user_features['posting_interval_std'].fillna(0)
        user_features['posting_interval_mean'] = user_features['posting_interval_mean'].fillna(0)
        
        # Activity regularization proxy (Coefficient of Variation of intervals)
        # High CV = erratic, Low CV (near 0) = perfectly regular (bot)
        user_features['activity_regularization_score'] = np.where(
            user_features['posting_interval_mean'] > 0,
            user_features['posting_interval_std'] / user_features['posting_interval_mean'],
            0
        )
        
        user_features = user_features.drop(columns=['total_tweets'])
        
        feature_columns = [c for c in user_features.columns if c != 'user_id']
        self.stats['engineered_features_count'] = len(feature_columns)
        self.stats['feature_columns'] = feature_columns
        
        logger.info(f"Temporal Feature Engineering Completed. Generated {len(feature_columns)} features.")
        return user_features

    def get_report(self) -> dict:
        return self.stats
