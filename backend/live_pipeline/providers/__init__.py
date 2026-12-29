import logging
from typing import Dict, Any

from .registry import ProviderRegistry
from .twitter_provider import TwitterProvider
from .instagram_provider import InstagramProvider
from .cache_provider import CacheProvider
from .demo_provider import DemoProvider

logger = logging.getLogger(__name__)


def _build_engagement_metrics(profile: Dict[str, Any], posts: list, source: str) -> Dict[str, Any]:
    post_count = len(posts)
    if post_count == 0:
        return {
            "avg_likes_per_post": 0.0,
            "avg_retweets_per_post": 0.0,
            "avg_replies_per_post": 0.0,
            "avg_quotes_per_post": 0.0,
            "avg_views_per_post": 0.0,
            "engagement_ratio": 0.0,
            "sample_size": 0,
            "source": source,
        }

    total_likes = sum(int(post.get("likes", 0)) for post in posts)
    total_retweets = sum(int(post.get("retweets", 0)) for post in posts)
    total_replies = sum(int(post.get("replies", 0)) for post in posts)
    total_quotes = sum(int(post.get("quotes", 0)) for post in posts)
    total_views = sum(int(post.get("views", 0)) for post in posts)
    followers = max(int(profile.get("followers_count", 0) or 0), 1)

    average_likes = total_likes / post_count
    average_retweets = total_retweets / post_count
    average_replies = total_replies / post_count
    average_quotes = total_quotes / post_count
    average_views = total_views / post_count
    engagement_ratio = (average_likes + average_retweets + average_replies + average_quotes) / followers

    return {
        "avg_likes_per_post": round(average_likes, 3),
        "avg_retweets_per_post": round(average_retweets, 3),
        "avg_replies_per_post": round(average_replies, 3),
        "avg_quotes_per_post": round(average_quotes, 3),
        "avg_views_per_post": round(average_views, 3),
        "engagement_ratio": round(engagement_ratio, 6),
        "sample_size": post_count,
        "source": source,
    }

async def fetch_live_profile(platform: str, username: str) -> Dict[str, Any]:
    """Fetches a standardized profile via the provider registry."""

    registry = ProviderRegistry()
    normalized_platform = (platform or 'twitter').lower()
    normalized_username = username.lstrip('@').strip()

    if normalized_platform not in {'twitter', 'instagram'}:
        logger.info("Unknown platform requested (%s); defaulting to Twitter chain.", normalized_platform)

    logger.info("Attempting %s chain for %s", normalized_platform, normalized_username)
    return await registry.fetch(normalized_platform, normalized_username)


__all__ = [
    'fetch_live_profile',
    'ProviderRegistry',
    'TwitterProvider',
    'InstagramProvider',
    'CacheProvider',
    'DemoProvider',
]
