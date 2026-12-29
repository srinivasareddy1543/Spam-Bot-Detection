import os
import json
import pandas as pd
from typing import Tuple
from .base_loader import BaseLoader, logger

class Twibot20Loader(BaseLoader):
    
    def __init__(self, base_path: str):
        self.dataset_name = "twibot20"
        self.file_path = os.path.join(base_path, self.dataset_name, "twibot20.json")
        
    def load(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Loads users, tweets, and graph data for Twibot-20.
        """
        if not os.path.exists(self.file_path):
            logger.warning(f"Twibot-20 file missing: {self.file_path}")
            return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
            
        with open(self.file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except Exception as e:
                logger.error(f"Failed to load Twibot20 JSON: {e}")
                return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
                
        users = []
        tweets = []
        graphs = []
        
        for item in data:
            user_id = item.get("ID")
            profile = item.get("profile", {})
            if profile is None:
                profile = {}
                
            # If label is in profile or domain
            # Often twibot20 has labels in separate train.json/test.json files. 
            # If label is missing, we default to genuine_user, but we should flag it.
            raw_label = item.get("label", profile.get("label", None))
            # Binary mapping if available
            account_type = "genuine_user" if str(raw_label) == "0" else "social_spambot" if str(raw_label) == "1" else "unknown"
            
            u_dict = {
                "user_id": user_id,
                "followers_count": profile.get("followers_count", 0),
                "friends_count": profile.get("friends_count", 0),
                "statuses_count": profile.get("statuses_count", 0),
                "favourites_count": profile.get("favourites_count", 0),
                "verified": profile.get("verified", False),
                "account_created_at": profile.get("created_at", None),
                "name": profile.get("name", ""),
                "screen_name": profile.get("screen_name", ""),
                "description": profile.get("description", "")
            }
            users.append(u_dict)
            
            # Load tweets
            item_tweets = item.get("tweet", [])
            if item_tweets:
                for t in item_tweets:
                    if isinstance(t, str):
                        # Some twibot representations just put text
                        t_dict = {"tweet_id": None, "user_id": user_id, "text": t, "created_at": None}
                    else:
                        t_dict = {
                            "tweet_id": t.get("id"),
                            "user_id": user_id,
                            "text": t.get("text", ""),
                            "created_at": t.get("created_at", "")
                        }
                    tweets.append(t_dict)
                    
            # Load neighbors
            neighbors = item.get("neighbor", {})
            if neighbors:
                following = neighbors.get("following", [])
                for f in following:
                    graphs.append({"source_user": user_id, "target_user": f, "relationship_type": "follows"})
                follower = neighbors.get("follower", [])
                for f in follower:
                    graphs.append({"source_user": f, "target_user": user_id, "relationship_type": "follows"})

        u_df = pd.DataFrame(users)
        t_df = pd.DataFrame(tweets)
        g_df = pd.DataFrame(graphs)
        
        u_df = self.standardize_users(u_df, self.dataset_name, account_type="unknown") # Will be updated if labels exist
        if not t_df.empty:
            t_df = self.standardize_tweets(t_df)
        if not g_df.empty:
            g_df = self.standardize_graph(g_df)
            
        logger.info(f"Twibot-20 total loaded: {len(u_df)} users, {len(t_df)} tweets, {len(g_df)} edges.")
        return u_df, t_df, g_df
