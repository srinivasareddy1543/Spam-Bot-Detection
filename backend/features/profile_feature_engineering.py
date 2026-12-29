import pandas as pd
import numpy as np
import logging
import re
from datetime import datetime

logger = logging.getLogger(__name__)

class ProfileFeatureEngineer:
    """Generates advanced profile features from cleaned user datasets."""
    
    def __init__(self):
        self.stats = {}
        
    def _safe_divide(self, a, b):
        return np.where(b == 0, 0, a / b)
        
    def _calculate_age(self, created_at, reference_date=pd.Timestamp('2020-01-01')):
        """Calculates account age in days up to a reference point or now if missing."""
        try:
            dates = pd.to_datetime(created_at, errors='coerce', utc=True)
            # Fill missing dates with the median or reference
            dates = dates.fillna(pd.Timestamp('2015-01-01', tz='UTC'))
            if reference_date.tz is None:
                reference_date = reference_date.tz_localize('UTC')
            age_days = (reference_date - dates).dt.days
            return np.where(age_days < 1, 1, age_days) # min 1 day
        except Exception as e:
            logger.error(f"Error parsing dates: {e}")
            return np.ones(len(created_at))

    def _entropy(self, s):
        """Calculates string entropy as a proxy for randomness in strings."""
        if not s or not isinstance(s, str):
            return 0
        p, lns = np.unique(list(s), return_counts=True)
        prob = lns / float(len(s))
        return -np.sum(prob * np.log2(prob))

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting Profile Feature Engineering...")
        features = pd.DataFrame(index=df.index)
        features['user_id'] = df['user_id']
        features['account_type'] = df['account_type'] # preserve target for modeling later
        
        # Numeric base
        followers = df.get('followers_count', 0)
        friends = df.get('friends_count', 0)
        statuses = df.get('statuses_count', 0)
        favorites = df.get('favourites_count', 0)
        
        # 1. Ratios and Rates
        features['follower_following_ratio'] = self._safe_divide(followers, friends)
        features['engagement_ratio'] = self._safe_divide(favorites, statuses)
        
        age_days = self._calculate_age(df.get('account_created_at'))
        features['account_age_days'] = age_days
        
        features['tweets_per_day'] = self._safe_divide(statuses, age_days)
        features['favorites_per_day'] = self._safe_divide(favorites, age_days)
        features['follower_growth_proxy'] = self._safe_divide(followers, age_days)
        
        # 2. Behavioral Scores
        features['activity_score'] = (features['tweets_per_day'] * 0.7) + (features['favorites_per_day'] * 0.3)
        features['social_reputation_score'] = self._safe_divide(followers, (followers + friends))
        
        desc = df.get('description', '').fillna('')
        name = df.get('name', '').fillna('')
        screen_name = df.get('screen_name', '').fillna('')
        
        has_desc = (desc.str.len() > 0).astype(int)
        has_name = (name.str.len() > 0).astype(int)
        is_verified = df.get('verified', False).astype(int)
        features['profile_completeness_score'] = (has_desc + has_name + is_verified) / 3.0
        
        # Consistency is loosely proxied by the balance of tweets and favorites
        features['posting_consistency_score'] = np.where(statuses > 0, 1.0 / (1.0 + np.abs(features['tweets_per_day'] - features['tweets_per_day'].mean())), 0)
        
        # 3. Bot Specific Flags
        features['suspicious_follow_ratio'] = (features['follower_following_ratio'] < 0.1).astype(int)
        
        # extreme activity: > 100 tweets per day
        features['extreme_activity_flag'] = (features['tweets_per_day'] > 100).astype(int)
        features['low_engagement_flag'] = ((statuses > 100) & (favorites < 5)).astype(int)
        
        # numeric ratio in screen_name
        def num_ratio(s):
            if not s or not isinstance(s, str): return 0
            nums = sum(c.isdigit() for c in s)
            return nums / max(len(s), 1)
            
        features['username_numeric_ratio'] = screen_name.apply(num_ratio)
        features['profile_entropy_score'] = screen_name.apply(self._entropy)
        
        # repeated behavior proxy
        features['repeated_behavior_score'] = features['extreme_activity_flag'] * features['low_engagement_flag']
        
        # Feature Group Tagging
        feature_columns = [c for c in features.columns if c not in ['user_id', 'account_type']]
        self.stats['engineered_features_count'] = len(feature_columns)
        self.stats['feature_columns'] = feature_columns
        
        logger.info(f"Profile Feature Engineering Completed. Generated {len(feature_columns)} features.")
        return features

    def get_report(self) -> dict:
        return self.stats
