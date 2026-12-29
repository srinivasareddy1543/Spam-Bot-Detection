import os
import logging
import pandas as pd
import numpy as np
import torch

logger = logging.getLogger(__name__)

class NodeFeatureBuilder:
    def __init__(self, base_dir: str):
        self.users_path = os.path.join(base_dir, 'datasets', 'features', 'master_feature_matrix.parquet')
        
    def build(self):
        logger.info("Building Node Features from engineered CatBoost features...")
        df = pd.read_parquet(self.users_path)
        
        # Remove unknown accounts
        df = df[df['account_type'] != 'unknown'].reset_index(drop=True)
        
        user_ids = df['user_id'].astype(str).tolist()
        
        # Encode targets consistently
        df['account_type'] = pd.Categorical(df['account_type'])
        class_names = df['account_type'].cat.categories.tolist()
        targets = torch.tensor(df['account_type'].cat.codes.values, dtype=torch.long)
        
        X = df.drop(columns=['user_id', 'account_type'])
        
        # In a full pipeline we would standard scale, but master_feature_matrix is already clean
        features = torch.tensor(X.values, dtype=torch.float)
        
        logger.info(f"Generated feature matrix of shape {features.shape} for {len(class_names)} classes.")
        return features, targets, user_ids, class_names
