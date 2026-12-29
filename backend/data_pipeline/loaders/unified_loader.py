import os
import yaml
import pandas as pd
from typing import Tuple
from .base_loader import logger
from .cresci_2015_loader import Cresci2015Loader
from .cresci_2017_loader import Cresci2017Loader
from .twibot20_loader import Twibot20Loader

class UnifiedLoader:
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
            
        self.base_path = self.config['datasets']['base_path']
        
    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Loads and unifies all datasets (cresci-2015, cresci-2017, twibot20).
        Ensures multi-class labeling is preserved.
        """
        logger.info("Starting Unified Dataset Loading...")
        
        all_users = []
        all_tweets = []
        all_graphs = []
        
        # 1. Load Cresci-2015
        if 'cresci_2015' in self.config['datasets']:
            c15 = Cresci2015Loader(self.base_path)
            u, t, g = c15.load(self.config['datasets']['cresci_2015']['subfolders'])
            all_users.append(u)
            all_tweets.append(t)
            all_graphs.append(g)
            
        # 2. Load Cresci-2017
        if 'cresci_2017' in self.config['datasets']:
            c17 = Cresci2017Loader(self.base_path)
            u, t, g = c17.load(self.config['datasets']['cresci_2017']['subfolders'])
            all_users.append(u)
            all_tweets.append(t)
            all_graphs.append(g)
            
        # 3. Load Twibot-20
        if 'twibot20' in self.config['datasets']:
            t20 = Twibot20Loader(self.base_path)
            u, t, g = t20.load()
            all_users.append(u)
            all_tweets.append(t)
            all_graphs.append(g)
            
        # Combine everything
        logger.info("Merging all datasets...")
        master_users = pd.concat(all_users, ignore_index=True) if all_users else pd.DataFrame()
        master_tweets = pd.concat(all_tweets, ignore_index=True) if all_tweets else pd.DataFrame()
        master_graph = pd.concat(all_graphs, ignore_index=True) if all_graphs else pd.DataFrame()
        
        logger.info(f"Unified Load Complete: {len(master_users)} Users, {len(master_tweets)} Tweets, {len(master_graph)} Edges.")
        
        return master_users, master_tweets, master_graph
