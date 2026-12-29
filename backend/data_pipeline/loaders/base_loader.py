import os
import pandas as pd
import logging
from typing import List, Dict, Optional

# Setup basic logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BaseLoader:
    """Base class for all dataset loaders to ensure standardized schemas and robust loading."""
    
    REQUIRED_USER_COLUMNS = [
        "user_id", "followers_count", "friends_count", 
        "statuses_count", "favourites_count", "verified", 
        "account_created_at", "source_dataset", "account_type",
        "description", "name", "screen_name"
    ]
    
    REQUIRED_TWEET_COLUMNS = [
        "tweet_id", "user_id", "text", "created_at",
        "retweet_count", "reply_count", "favorite_count", "num_hashtags", "num_urls", "num_mentions"
    ]

    REQUIRED_GRAPH_COLUMNS = [
        "source_user", "target_user", "relationship_type"
    ]

    @staticmethod
    def _read_csv_safe(file_path: str, **kwargs) -> pd.DataFrame:
        """Safely read a CSV file, handling encoding and low_memory warnings."""
        if not os.path.exists(file_path):
            logger.warning(f"File not found: {file_path}")
            return pd.DataFrame()
        
        try:
            # First try standard encoding
            df = pd.read_csv(file_path, low_memory=False, **kwargs)
        except UnicodeDecodeError:
            try:
                # Fallback for twitter data which often has weird encodings
                df = pd.read_csv(file_path, low_memory=False, encoding='utf-8', encoding_errors='replace', **kwargs)
            except Exception as e:
                logger.error(f"Failed to read {file_path} with utf-8-replace: {e}")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"Failed to read {file_path}: {e}")
            return pd.DataFrame()
            
        logger.info(f"Loaded {len(df)} rows from {file_path}")
        return df

    def standardize_users(self, df: pd.DataFrame, dataset_name: str, account_type: str) -> pd.DataFrame:
        """Enforces standard schema for user profiles."""
        if df.empty:
            return pd.DataFrame(columns=self.REQUIRED_USER_COLUMNS)
            
        # Map common aliases (like 'id' to 'user_id')
        col_map = {
            'id': 'user_id',
            'followers': 'followers_count',
            'friends': 'friends_count',
            'statuses': 'statuses_count',
            'favourites': 'favourites_count',
            'created_at': 'account_created_at'
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        
        # Add required custom columns
        df['source_dataset'] = dataset_name
        df['account_type'] = account_type
        
        # Ensure all required columns exist, fill with None if missing
        for col in self.REQUIRED_USER_COLUMNS:
            if col not in df.columns:
                df[col] = None
                
        # Drop extra columns to save memory
        df = df[self.REQUIRED_USER_COLUMNS]
        
        # Clean duplicates if any within this specific subset
        initial_len = len(df)
        df = df.drop_duplicates(subset=['user_id'], keep='last')
        if initial_len > len(df):
            logger.info(f"Removed {initial_len - len(df)} duplicate users in {dataset_name} ({account_type})")
            
        return df
        
    def standardize_tweets(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enforces standard schema for tweets."""
        if df.empty:
            return pd.DataFrame(columns=self.REQUIRED_TWEET_COLUMNS)
            
        col_map = {
            'id': 'tweet_id'
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        
        for col in self.REQUIRED_TWEET_COLUMNS:
            if col not in df.columns:
                df[col] = 0 if col.startswith('num_') or col.endswith('_count') else None
                
        df = df[self.REQUIRED_TWEET_COLUMNS]
        
        initial_len = len(df)
        df = df.drop_duplicates(subset=['tweet_id'], keep='last')
        if initial_len > len(df):
            logger.info(f"Removed {initial_len - len(df)} duplicate tweets")
            
        return df

    def standardize_graph(self, df: pd.DataFrame, relationship_type: str = "follows") -> pd.DataFrame:
        """Enforces standard schema for edge lists (followers/friends)."""
        if df.empty:
            return pd.DataFrame(columns=self.REQUIRED_GRAPH_COLUMNS)
            
        # Typically followers/friends CSVs have 'source' and 'target'
        # E.g. in Cresci followers.csv: source, target
        col_map = {
            'source': 'source_user',
            'target': 'target_user'
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        
        df['relationship_type'] = relationship_type
        
        for col in self.REQUIRED_GRAPH_COLUMNS:
            if col not in df.columns:
                df[col] = None
                
        df = df[self.REQUIRED_GRAPH_COLUMNS]
        return df
