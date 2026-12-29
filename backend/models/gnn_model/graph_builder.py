import os
import logging
import pandas as pd
import torch

logger = logging.getLogger(__name__)

class GraphBuilder:
    def __init__(self, base_dir: str):
        self.edges_path = os.path.join(base_dir, 'datasets', 'cleaned', 'clean_graph.parquet')
        
    def build(self, user_ids):
        logger.info("Building PyTorch Geometric Graph Edge Index...")
        
        if not os.path.exists(self.edges_path):
            logger.warning("Graph edges file not found! Generating an empty graph for structural pipeline.")
            return torch.empty((2, 0), dtype=torch.long)
            
        edges_df = pd.read_parquet(self.edges_path)
        
        # Create mapping from user_id (string/int) to contiguous indices 0...N
        user_to_idx = {str(uid): i for i, uid in enumerate(user_ids)}
        
        edges_df['source_user'] = edges_df['source_user'].astype(str)
        edges_df['target_user'] = edges_df['target_user'].astype(str)
        
        # Filter edges to only those where both nodes exist in our node feature matrix
        mask = edges_df['source_user'].isin(user_to_idx) & edges_df['target_user'].isin(user_to_idx)
        edges_df = edges_df[mask]
        
        src_idx = edges_df['source_user'].map(user_to_idx).values
        dst_idx = edges_df['target_user'].map(user_to_idx).values
        
        edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
        logger.info(f"Generated Edge Index of shape {edge_index.shape} ({edge_index.shape[1]} valid edges).")
        
        return edge_index
