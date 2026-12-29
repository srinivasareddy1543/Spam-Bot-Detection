import os
import logging
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from node_feature_builder import NodeFeatureBuilder
from graph_builder import GraphBuilder

logger = logging.getLogger(__name__)

class GNNDataModule:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.catboost_ckpt = os.path.join(base_dir, 'models', 'catboost_model', 'checkpoints')
        
    def get_data(self):
        # Build features
        feature_builder = NodeFeatureBuilder(self.base_dir)
        x, y, user_ids, class_names = feature_builder.build()
        
        # Build graph
        graph_builder = GraphBuilder(self.base_dir)
        edge_index = graph_builder.build(user_ids)
        
        # Load precise CatBoost indices
        train_idx = np.load(os.path.join(self.catboost_ckpt, 'train_idx.npy'))
        val_idx = np.load(os.path.join(self.catboost_ckpt, 'val_idx.npy'))
        test_idx = np.load(os.path.join(self.catboost_ckpt, 'test_idx.npy'))
        
        # Map original dataframe indices to the newly reset 0...N range of our Node features
        # Note: In NodeFeatureBuilder, we did: df = df[df['account_type'] != 'unknown'].reset_index(drop=True)
        # This matches what we did in CatBoost! The indices in train_idx are exactly these 0...N values
        # assuming CatBoost also dropped 'unknown' and didn't reset_index, wait!
        # In CatBoost: df = df[df['account_type'] != 'unknown']
        # train_test_split was called, and indices were saved. The indices belong to the original dataframe!
        # If we reset_index here, the mapping will break.
        # Let's fix that internally here:
        
        users_df = pd.read_parquet(os.path.join(self.base_dir, 'datasets', 'features', 'master_feature_matrix.parquet'))
        users_df_filtered = users_df[users_df['account_type'] != 'unknown']
        
        # We need the positions of train_idx in the 0...N space
        # Original indices to row position map:
        pos_map = {orig_idx: pos for pos, orig_idx in enumerate(users_df_filtered.index)}
        
        train_mask = torch.zeros(len(x), dtype=torch.bool)
        val_mask = torch.zeros(len(x), dtype=torch.bool)
        test_mask = torch.zeros(len(x), dtype=torch.bool)
        
        for idx in train_idx: train_mask[pos_map[idx]] = True
        for idx in val_idx: val_mask[pos_map[idx]] = True
        for idx in test_idx: test_mask[pos_map[idx]] = True
        
        data = Data(x=x, edge_index=edge_index, y=y)
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        
        logger.info(f"Graph Data Object: {data}")
        logger.info(f"Train nodes: {train_mask.sum()}, Val nodes: {val_mask.sum()}, Test nodes: {test_mask.sum()}")
        
        return data, class_names, user_ids
