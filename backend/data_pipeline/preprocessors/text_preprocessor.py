import pandas as pd
import numpy as np
import re
import logging

logger = logging.getLogger(__name__)

class TextPreprocessor:
    """Preprocesses tweets: handles encodings, extracts hashtags/urls/mentions, creates flags."""
    
    def __init__(self):
        self.stats = {}
        
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting Text Preprocessing...")
        df = df.copy()
        
        # Ensure text is string and handle nulls safely
        df['text'] = df['text'].fillna("").astype(str)
        
        # 1. Feature Flags Extraction BEFORE destructive cleaning
        df['has_url'] = df['text'].str.contains(r'http[s]?://|www\.', case=False).astype(int)
        df['has_hashtag'] = df['text'].str.contains(r'#\w+').astype(int)
        df['has_mentions'] = df['text'].str.contains(r'@\w+').astype(int)
        
        df['url_count'] = df['text'].str.count(r'http[s]?://|www\.')
        df['hashtag_count'] = df['text'].str.count(r'#\w+')
        df['mention_count'] = df['text'].str.count(r'@\w+')
        
        df['text_length'] = df['text'].str.len()
        
        # 2. Text Cleaning
        # Lowercase
        df['clean_text'] = df['text'].str.lower()
        
        # Whitespace normalization
        df['clean_text'] = df['clean_text'].apply(lambda x: re.sub(r'\s+', ' ', x).strip())
        
        # Emojis are left intact as they provide context to BERT, 
        # but corrupted unicode can be ignored or handled by BERT tokenizer later.
        
        self.stats['total_tweets_processed'] = len(df)
        self.stats['empty_tweets_after_cleaning'] = (df['clean_text'] == "").sum()
        
        # We don't drop empty tweets here to maintain the relational integrity, we just flag them.
        
        logger.info("Text Preprocessing Completed.")
        return df

    def get_report(self) -> dict:
        return self.stats
