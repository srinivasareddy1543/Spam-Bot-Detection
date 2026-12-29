import os
import pandas as pd
from typing import Dict, Tuple
from .base_loader import BaseLoader, logger

class Cresci2015Loader(BaseLoader):
    
    def __init__(self, base_path: str):
        self.dataset_name = "cresci-2015"
        self.base_path = os.path.join(base_path, self.dataset_name)
        
    def load(self, subfolders: Dict[str, list]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Loads users, tweets, and graph data for Cresci-2015 based on the configured mapping.
        
        Args:
            subfolders: Dict mapping account_type to list of subfolder names.
                        e.g. {"fake_follower": ["E13.csv", "FSF.csv", "INT.csv"], "genuine_user": ["TFP.csv"]}
                        
        Returns:
            Tuple of (users_df, tweets_df, graph_df)
        """
        all_users = []
        all_tweets = []
        all_graphs = []
        
        for account_type, folder_list in subfolders.items():
            for folder in folder_list:
                dir_path = os.path.join(self.base_path, folder)
                if not os.path.exists(dir_path):
                    logger.warning(f"Cresci-2015 subfolder missing: {dir_path}")
                    continue
                    
                # 1. Load users
                users_path = os.path.join(dir_path, "users.csv")
                u_df = self._read_csv_safe(users_path)
                if not u_df.empty:
                    u_df = self.standardize_users(u_df, self.dataset_name, account_type)
                    all_users.append(u_df)
                    
                # 2. Load tweets
                tweets_path = os.path.join(dir_path, "tweets.csv")
                t_df = self._read_csv_safe(tweets_path)
                if not t_df.empty:
                    t_df = self.standardize_tweets(t_df)
                    all_tweets.append(t_df)
                    
                # 3. Load graph (followers and friends)
                followers_path = os.path.join(dir_path, "followers.csv")
                f_df = self._read_csv_safe(followers_path)
                if not f_df.empty:
                    f_df = self.standardize_graph(f_df, relationship_type="follows")
                    all_graphs.append(f_df)
                    
                friends_path = os.path.join(dir_path, "friends.csv")
                fr_df = self._read_csv_safe(friends_path)
                if not fr_df.empty:
                    fr_df = self.standardize_graph(fr_df, relationship_type="friend")
                    all_graphs.append(fr_df)
                    
        users_combined = pd.concat(all_users, ignore_index=True) if all_users else pd.DataFrame(columns=self.REQUIRED_USER_COLUMNS)
        tweets_combined = pd.concat(all_tweets, ignore_index=True) if all_tweets else pd.DataFrame(columns=self.REQUIRED_TWEET_COLUMNS)
        graphs_combined = pd.concat(all_graphs, ignore_index=True) if all_graphs else pd.DataFrame(columns=self.REQUIRED_GRAPH_COLUMNS)
        
        logger.info(f"Cresci-2015 total loaded: {len(users_combined)} users, {len(tweets_combined)} tweets, {len(graphs_combined)} edges.")
        return users_combined, tweets_combined, graphs_combined
