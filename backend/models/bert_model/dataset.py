import os
import logging
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

class TweetDataset(Dataset):
    def __init__(self, encodings, labels, texts, user_ids):
        self.encodings = encodings
        self.labels = labels
        self.texts = texts
        self.user_ids = user_ids

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels) if self.labels is not None else len(self.encodings['input_ids'])

class BERTDataModule:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.tweets_path = os.path.join(base_dir, 'datasets', 'cleaned', 'clean_tweets.parquet')
        self.users_path = os.path.join(base_dir, 'datasets', 'features', 'master_feature_matrix.parquet')
        self.catboost_ckpt = os.path.join(base_dir, 'models', 'catboost_model', 'checkpoints')
        
    def get_user_splits(self):
        """Loads the exact user splits used by CatBoost to prevent ensemble leakage."""
        logger.info("Loading CatBoost user splits to ensure perfect alignment...")
        users_df = pd.read_parquet(self.users_path)
        
        train_idx = np.load(os.path.join(self.catboost_ckpt, 'train_idx.npy'))
        val_idx = np.load(os.path.join(self.catboost_ckpt, 'val_idx.npy'))
        test_idx = np.load(os.path.join(self.catboost_ckpt, 'test_idx.npy'))
        
        train_users = set(users_df.loc[train_idx, 'user_id'])
        val_users = set(users_df.loc[val_idx, 'user_id'])
        test_users = set(users_df.loc[test_idx, 'user_id'])
        
        return train_users, val_users, test_users
        
    def load_and_sample(self, max_tweets_per_user=10):
        """Loads tweets, caps them per user, and splits them."""
        train_users, val_users, test_users = self.get_user_splits()
        
        # We need users_df to get account_type
        users_df = pd.read_parquet(self.users_path)[['user_id', 'account_type']]
        
        logger.info("Loading cleaned tweets...")
        tweets_df = pd.read_parquet(self.tweets_path)
        
        logger.info("Merging account_type into tweets...")
        tweets_df = pd.merge(tweets_df, users_df, on='user_id', how='inner')
        
        # Remove unknown accounts
        tweets_df = tweets_df[tweets_df['account_type'] != 'unknown']
        
        # Sample capping
        logger.info(f"Capping tweets to {max_tweets_per_user} per user to balance dataset...")
        # Sample directly without sorting
        sampled_tweets = tweets_df.groupby('user_id').apply(
            lambda x: x.sample(n=min(len(x), max_tweets_per_user), random_state=42)
        ).reset_index(drop=True)
        
        logger.info(f"Total tweets reduced from {len(tweets_df)} to {len(sampled_tweets)} for balanced BERT training.")
        
        # Split
        train_df = sampled_tweets[sampled_tweets['user_id'].isin(train_users)].copy()
        val_df = sampled_tweets[sampled_tweets['user_id'].isin(val_users)].copy()
        test_df = sampled_tweets[sampled_tweets['user_id'].isin(test_users)].copy()
        
        # Encode targets consistently
        train_df['account_type'] = pd.Categorical(train_df['account_type'])
        class_names = train_df['account_type'].cat.categories.tolist()
        
        for df in [train_df, val_df, test_df]:
            df['target'] = pd.Categorical(df['account_type'], categories=class_names).codes
            
        logger.info(f"Train Tweets: {len(train_df)}, Val Tweets: {len(val_df)}, Test Tweets: {len(test_df)}")
        return train_df, val_df, test_df, class_names
