"""
Text Feature Generator for Live Profiles.
Derives semantic/linguistic features from post text matching training schema.
"""
import re
import numpy as np
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

SPAM_KEYWORDS = [
    'follow back', 'followback', 'free', 'click link', 'earn money',
    'crypto', 'bitcoin', 'giveaway', 'win', 'prize', 'dm me', 'check bio',
    'make money', 'get rich', 'forex', 'nft', 'investment', 'opportunity',
    'limited time', 'buy now', 'subscribe', 'promotion', 'discount', 'sale',
    'followers', 'gain followers', 'get followers'
]

EMOJI_PATTERN = re.compile(
    "[\U00010000-\U0010ffff]", flags=re.UNICODE
)


def extract_text_features(posts: List[Dict[str, Any]]) -> Dict[str, float]:
    """Derives text features from a list of post dicts with 'text' field."""

    defaults = {
        'avg_tweet_length': 0.0,
        'uppercase_ratio': 0.0,
        'punctuation_density': 0.0,
        'spam_keyword_score': 0.0,
        'emoji_density': 0.0,
        'url_density': 0.0,
        'hashtag_density': 0.0,
        'mention_density': 0.0,
    }

    if not posts:
        logger.debug("No posts for text feature extraction. Using defaults.")
        return defaults

    texts = [p.get('text', '') or '' for p in posts]
    texts = [t for t in texts if t.strip()]

    if not texts:
        return defaults

    # --- Avg Tweet Length ---
    avg_tweet_length = float(np.mean([len(t) for t in texts]))

    # --- Uppercase Ratio ---
    def _uppercase_ratio(text: str) -> float:
        letters = [c for c in text if c.isalpha()]
        if not letters:
            return 0.0
        return sum(1 for c in letters if c.isupper()) / len(letters)
    
    uppercase_ratio = float(np.mean([_uppercase_ratio(t) for t in texts]))

    # --- Punctuation Density ---
    def _punct_density(text: str) -> float:
        puncts = sum(1 for c in text if c in '!?.,;:()[]{}')
        return puncts / max(len(text), 1)
    
    punctuation_density = float(np.mean([_punct_density(t) for t in texts]))

    # --- Spam Keyword Score ---
    def _spam_score(text: str) -> float:
        text_lower = text.lower()
        matches = sum(1 for kw in SPAM_KEYWORDS if kw in text_lower)
        return min(matches / 5.0, 1.0)
    
    spam_keyword_score = float(np.mean([_spam_score(t) for t in texts]))

    # --- Emoji Density ---
    def _emoji_density(text: str) -> float:
        emojis = EMOJI_PATTERN.findall(text)
        return len(emojis) / max(len(text.split()), 1)
    
    emoji_density = float(np.mean([_emoji_density(t) for t in texts]))

    # --- URL Density ---
    url_pattern = re.compile(r'https?://\S+|www\.\S+')
    def _url_density(text: str) -> float:
        urls = url_pattern.findall(text)
        return len(urls) / max(len(text.split()), 1)
    
    url_density = float(np.mean([_url_density(t) for t in texts]))

    # --- Hashtag Density ---
    def _hashtag_density(text: str) -> float:
        tags = re.findall(r'#\w+', text)
        return len(tags) / max(len(text.split()), 1)
    
    hashtag_density = float(np.mean([_hashtag_density(t) for t in texts]))

    # --- Mention Density ---
    def _mention_density(text: str) -> float:
        mentions = re.findall(r'@\w+', text)
        return len(mentions) / max(len(text.split()), 1)
    
    mention_density = float(np.mean([_mention_density(t) for t in texts]))

    logger.debug(f"Text features: avg_len={avg_tweet_length:.1f}, spam_score={spam_keyword_score:.3f}, "
                 f"url_density={url_density:.3f}, hashtag_density={hashtag_density:.3f}")

    return {
        'avg_tweet_length': avg_tweet_length,
        'uppercase_ratio': uppercase_ratio,
        'punctuation_density': punctuation_density,
        'spam_keyword_score': spam_keyword_score,
        'emoji_density': emoji_density,
        'url_density': url_density,
        'hashtag_density': hashtag_density,
        'mention_density': mention_density,
    }
