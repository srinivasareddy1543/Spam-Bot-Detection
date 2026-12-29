import pandas as pd
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

class LeakageDetector:
    """Detects and mitigates data leakage risks such as duplicate users or tweets."""
    
    @staticmethod
    def remove_duplicates(users_df: pd.DataFrame, tweets_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Removes duplicate users across all combined datasets."""
        logger.info("Starting Data Leakage Checks...")
        
        initial_users = len(users_df)
        initial_tweets = len(tweets_df)
        
        # Identify users that appear multiple times (potentially in different classes)
        user_counts = users_df['user_id'].value_counts()
        duplicates = user_counts[user_counts > 1].index.tolist()
        
        if duplicates:
            logger.warning(f"Found {len(duplicates)} overlapping user accounts across datasets! Resolving...")
            # For resolution, we keep the first occurrence or specific logic.
            # Here we just drop duplicates entirely to be strictly safe against leakage.
            # Or we keep 'last' assuming newer dataset is better. Let's drop them to be safe.
            users_df = users_df.drop_duplicates(subset=['user_id'], keep='first')
            
        users_removed = initial_users - len(users_df)
        if users_removed > 0:
            logger.info(f"Leakage Prevented: Removed {users_removed} duplicate user records.")
            
        # Remove duplicate tweets
        if not tweets_df.empty and 'tweet_id' in tweets_df.columns:
            # We want to remove tweets with duplicate tweet_ids
            # Drop null tweet_ids first, they shouldn't exist
            tweets_df = tweets_df.dropna(subset=['tweet_id'])
            tweets_df = tweets_df.drop_duplicates(subset=['tweet_id'], keep='first')
            
            tweets_removed = initial_tweets - len(tweets_df)
            if tweets_removed > 0:
                logger.info(f"Leakage Prevented: Removed {tweets_removed} duplicate tweets.")
                
        # Remove tweets belonging to users that no longer exist
        if not tweets_df.empty:
            valid_users = set(users_df['user_id'])
            tweets_df = tweets_df[tweets_df['user_id'].isin(valid_users)]
            orphaned_tweets = initial_tweets - len(tweets_df) - (tweets_removed if 'tweets_removed' in locals() else 0)
            if orphaned_tweets > 0:
                logger.info(f"Leakage Prevented: Removed {orphaned_tweets} orphaned tweets belonging to removed users.")
                
        logger.info("Leakage checks passed successfully.")
        return users_df, tweets_df
