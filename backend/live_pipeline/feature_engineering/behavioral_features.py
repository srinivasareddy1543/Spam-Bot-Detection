"""
Behavioral Feature Generator for Live Profiles.
Generates the same behavioral features used in training from raw scraped data.
"""
import numpy as np
import re
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

SPAM_KEYWORDS = [
    'follow back', 'followback', 'free', 'click link', 'earn money',
    'crypto', 'bitcoin', 'giveaway', 'win', 'prize', 'dm me', 'check bio',
    'make money', 'get rich', 'forex', 'nft', 'investment', 'opportunity',
    'limited time', 'buy now', 'subscribe'
]


def extract_behavioral_features(profile: Dict[str, Any]) -> Dict[str, float]:
    """Derives behavioral features from a raw social profile dict."""
    
    followers = max(profile.get('followers_count', 0), 0)
    following = max(profile.get('following_count', 0), 0)
    statuses = max(profile.get('statuses_count', 0), 0)
    account_age_days = max(profile.get('account_age_days', 1), 1)
    favorites = max(profile.get('favourites_count', profile.get('favorites_count', 0)), 0)
    bio = profile.get('bio', '') or ''
    username = profile.get('username', '') or ''
    verified = profile.get('verified', False)
    is_business_account = profile.get('is_business_account', False)

    # --- Ratios ---
    follower_following_ratio = followers / max(following, 1)
    tweets_per_day = statuses / account_age_days
    favorites_per_day = favorites / account_age_days

    # --- Engagement ratio ---
    posts = profile.get('posts', [])
    if posts:
        total_likes = sum(p.get('likes', 0) for p in posts)
        total_retweets = sum(p.get('retweets', 0) for p in posts)
        engagement_ratio = (total_likes + total_retweets) / max(len(posts) * max(followers, 1), 1)
    else:
        engagement_ratio = 0.0

    # --- Social Reputation Score (proxy) ---
    social_reputation_score = followers / max(followers + following + 1, 1)

    # --- Posting Consistency Score (proxy - requires timestamps for proper calc) ---
    # Without full temporal data, approximate from posts count vs expected
    posting_consistency_score = min(tweets_per_day / 10.0, 1.0)

    # --- Posting Activity Score (new for Instagram) ---
    posting_activity_score = min(tweets_per_day / 5.0, 1.0)  # Normalized 0-1

    # --- Suspicious Follow Ratio ---
    suspicious_follow_ratio = 1 if (following > 0 and follower_following_ratio < 0.1 and following > 500) else 0

    # --- Extreme Activity Flag ---
    extreme_activity_flag = 1 if tweets_per_day > 50 else 0

    # --- Low Engagement Flag ---
    low_engagement_flag = 1 if (followers > 100 and engagement_ratio < 0.001) else 0

    # --- Username Numeric Ratio ---
    numerics = sum(c.isdigit() for c in username)
    username_numeric_ratio = numerics / max(len(username), 1)

    # --- Bio Length (new for Instagram) ---
    bio_length = len(bio)

    # --- Profile Entropy Score (Shannon entropy of bio) ---
    if bio:
        bio_lower = bio.lower()
        freqs = [bio_lower.count(c) / len(bio_lower) for c in set(bio_lower)]
        profile_entropy_score = -sum(p * np.log2(p + 1e-10) for p in freqs)
    else:
        profile_entropy_score = 0.0

    # --- Verified Flag (new for Instagram) ---
    verified_flag = 1 if verified else 0

    # --- Business Flag (new for Instagram) ---
    business_flag = 1 if is_business_account else 0

    logger.debug(f"Behavioral features: ratio={follower_following_ratio:.3f}, "
                 f"tweets_per_day={tweets_per_day:.3f}, engagement={engagement_ratio:.5f}")

    return {
        'follower_following_ratio': float(follower_following_ratio),
        'engagement_ratio': float(engagement_ratio),
        'account_age_days': int(account_age_days),
        'tweets_per_day': float(tweets_per_day),
        'favorites_per_day': float(favorites_per_day),
        'social_reputation_score': float(social_reputation_score),
        'posting_consistency_score': float(posting_consistency_score),
        'posting_activity_score': float(posting_activity_score),
        'suspicious_follow_ratio': int(suspicious_follow_ratio),
        'extreme_activity_flag': int(extreme_activity_flag),
        'low_engagement_flag': int(low_engagement_flag),
        'username_numeric_ratio': float(username_numeric_ratio),
        'profile_entropy_score': float(profile_entropy_score),
        'bio_length': int(bio_length),
        'verified_flag': int(verified_flag),
        'business_flag': int(business_flag),
    }
