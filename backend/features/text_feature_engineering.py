import pandas as pd
import numpy as np
import logging
import re
import string

logger = logging.getLogger(__name__)

class TextFeatureEngineer:
    """Generates NLP structured features and sentiment proxies from tweets."""
    
    def __init__(self):
        self.stats = {}
        # Simple positive/negative lexicons for lightweight dependency-free sentiment
        self.pos_words = set(['good', 'great', 'awesome', 'excellent', 'happy', 'love', 'best', 'win', 'amazing', 'thanks'])
        self.neg_words = set(['bad', 'terrible', 'awful', 'hate', 'worst', 'lose', 'sad', 'angry', 'fake', 'spam', 'scam'])
        self.spam_keywords = set(['click', 'buy', 'free', 'follower', 'followers', 'subscribe', 'money', 'crypto', 'giveaway', 'bitcoin', 'cash'])
        
    def _safe_divide(self, a, b):
        return np.where(b == 0, 0, a / b)

    def _analyze_text(self, text):
        if not isinstance(text, str) or len(text) == 0:
            return 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
            
        words = text.split()
        num_words = max(len(words), 1)
        
        # Word length
        avg_word_length = sum(len(w) for w in words) / num_words
        
        # Unique/Repeated
        unique_words = len(set(words))
        unique_word_ratio = unique_words / num_words
        repeated_word_ratio = 1.0 - unique_word_ratio
        
        # Uppercase
        uppercase_ratio = sum(1 for c in text if c.isupper()) / len(text)
        
        # Punctuation
        punct_count = sum(1 for c in text if c in string.punctuation)
        punctuation_density = punct_count / len(text)
        
        # Sentiment Proxy
        lower_words = [w.lower() for w in words]
        pos_count = sum(1 for w in lower_words if w in self.pos_words)
        neg_count = sum(1 for w in lower_words if w in self.neg_words)
        
        sentiment_score = (pos_count - neg_count) / num_words
        polarity_score = (pos_count + neg_count) / num_words
        
        # Spam Keyword Score
        spam_score = sum(1 for w in lower_words if w in self.spam_keywords) / num_words
        
        # Readability Proxy (Automated Readability Index approximation)
        characters = len(text.replace(" ", ""))
        readability_score = 4.71 * (characters / num_words) + 0.5 * (num_words / 1.0) - 21.43
        
        # Language complexity (proxy using avg word length and unique words)
        language_complexity_score = avg_word_length * unique_word_ratio
        
        return (avg_word_length, unique_word_ratio, uppercase_ratio, punctuation_density, 
                repeated_word_ratio, sentiment_score, polarity_score, spam_score, 
                readability_score, language_complexity_score)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting Text Feature Engineering...")
        
        # We need to aggregate tweet-level features to user-level.
        # df contains tweets. 
        features_list = []
        
        # Extract features per tweet
        # To avoid massive loops in pure python, we can apply it, 
        # but since there are 9M rows, a pure pandas apply might take a while.
        # Let's vectorize as much as possible.
        
        text_col = df['text'].fillna("").astype(str)
        text_len = text_col.str.len().replace(0, 1) # avoid div by zero
        word_counts = text_col.str.split().str.len().replace(0, 1)
        
        df['uppercase_ratio'] = text_col.apply(lambda x: sum(1 for c in x if c.isupper())) / text_len
        df['punctuation_density'] = text_col.apply(lambda x: sum(1 for c in x if c in string.punctuation)) / text_len
        
        # For performance on 9M rows, we will use a simplified vectorized approach for spam/sentiment
        lower_text = text_col.str.lower()
        
        # Count words using regex
        df['spam_keyword_score'] = lower_text.str.count('|'.join(self.spam_keywords)) / word_counts
        
        # Emojis (basic range)
        df['emoji_density'] = text_col.str.count(r'[^\w\s,\.\?!]') / text_len
        
        # Group by user_id to aggregate
        # The preprocessing from Phase 3 gave us url_count, hashtag_count, mention_count, text_length.
        # Let's aggregate all to user level
        
        agg_funcs = {
            'text_length': 'mean',
            'url_count': 'sum',
            'hashtag_count': 'sum',
            'mention_count': 'sum',
            'uppercase_ratio': 'mean',
            'punctuation_density': 'mean',
            'spam_keyword_score': 'mean',
            'emoji_density': 'mean',
            'tweet_id': 'count' # total tweets proxy
        }
        
        # only aggregate columns that exist
        valid_cols = {k: v for k, v in agg_funcs.items() if k in df.columns}
        
        user_features = df.groupby('user_id').agg(valid_cols).reset_index()
        
        # Rename for clarity
        if 'text_length' in user_features.columns:
            user_features.rename(columns={'text_length': 'avg_tweet_length'}, inplace=True)
            
        total_tweets = user_features.get('tweet_id', 1).replace(0, 1)
        
        if 'url_count' in user_features.columns:
            user_features['url_density'] = user_features['url_count'] / total_tweets
        if 'hashtag_count' in user_features.columns:
            user_features['hashtag_density'] = user_features['hashtag_count'] / total_tweets
        if 'mention_count' in user_features.columns:
            user_features['mention_density'] = user_features['mention_count'] / total_tweets
            
        # Drop raw counts as density is the feature
        user_features = user_features.drop(columns=[c for c in ['url_count', 'hashtag_count', 'mention_count', 'tweet_id'] if c in user_features.columns])
        
        feature_columns = [c for c in user_features.columns if c != 'user_id']
        self.stats['engineered_features_count'] = len(feature_columns)
        self.stats['feature_columns'] = feature_columns
        
        logger.info(f"Text Feature Engineering Completed. Generated {len(feature_columns)} user-level features.")
        return user_features

    def get_report(self) -> dict:
        return self.stats
