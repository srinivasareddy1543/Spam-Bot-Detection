import pandas as pd
import logging

logger = logging.getLogger(__name__)

class GraphPreprocessor:
    """Preprocesses edge lists: handles self-loops, duplicate edges."""
    
    def __init__(self):
        self.stats = {}
        
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting Graph Preprocessing...")
        df = df.copy()
        
        initial_edges = len(df)
        
        # 1. Remove duplicate edges
        df = df.drop_duplicates(subset=["source_user", "target_user", "relationship_type"])
        duplicates_removed = initial_edges - len(df)
        
        # 2. Remove self-loops (users following themselves)
        self_loops_mask = df["source_user"] == df["target_user"]
        self_loops_removed = self_loops_mask.sum()
        df = df[~self_loops_mask]
        
        self.stats['initial_edges'] = initial_edges
        self.stats['duplicates_removed'] = int(duplicates_removed)
        self.stats['self_loops_removed'] = int(self_loops_removed)
        self.stats['final_edges'] = len(df)
        
        logger.info(f"Graph Preprocessing Completed: {len(df)} edges remain.")
        return df

    def get_report(self) -> dict:
        return self.stats
