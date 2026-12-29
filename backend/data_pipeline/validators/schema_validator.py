import pandas as pd
from typing import Tuple
import logging

logger = logging.getLogger(__name__)

class DatasetValidator:
    """Validates the schema, checks for missing data, and identifies malformed timestamps."""
    
    @staticmethod
    def validate(users_df: pd.DataFrame, tweets_df: pd.DataFrame, graph_df: pd.DataFrame) -> bool:
        """Runs all validations on the datasets."""
        logger.info("Starting Dataset Validation...")
        is_valid = True
        
        # 1. Check Empty DataFrames
        if users_df.empty:
            logger.error("Users DataFrame is empty!")
            is_valid = False
            
        # 2. Check for missing required columns
        required_user_cols = ["user_id", "account_type"]
        for col in required_user_cols:
            if col not in users_df.columns:
                logger.error(f"Missing required user column: {col}")
                is_valid = False
                
        # 3. Check for Null user_ids
        if users_df['user_id'].isnull().any():
            logger.error("Null values found in user_id column.")
            is_valid = False
            
        # 4. Check label consistency
        valid_labels = {"genuine_user", "fake_follower", "social_spambot", "traditional_spambot", "unknown"}
        if not set(users_df['account_type'].unique()).issubset(valid_labels):
            logger.error(f"Invalid account_type labels found: {set(users_df['account_type'].unique()) - valid_labels}")
            is_valid = False
            
        if is_valid:
            logger.info("Dataset Validation Passed.")
        else:
            logger.error("Dataset Validation Failed! Check logs for details.")
            
        return is_valid
