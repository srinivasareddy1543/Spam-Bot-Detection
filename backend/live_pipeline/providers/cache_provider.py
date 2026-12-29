import asyncio
from typing import Any, Dict, List

from .base_provider import BaseProvider


class CacheProvider(BaseProvider):
    """Cache fallback provider backed by the live profile cache."""

    def __init__(self, platform: str = "twitter"):
        self.platform = (platform or "twitter").lower()

    def _cache_key(self, username: str) -> str:
        return f"{self.platform}_{username.lstrip('@').strip()}"

    async def fetch_profile(self, username: str) -> Dict[str, Any]:
        from live_pipeline.cache.live_cache import profile_cache

        await asyncio.sleep(0)
        cached = profile_cache.get(self._cache_key(username))
        if cached:
            cached_profile = dict(cached)
            cached_profile["source"] = "live_cache"
            cached_profile.setdefault("profile_source", "live_cache")
            cached_profile.setdefault("posts_source", "live_cache")
            cached_profile.setdefault("recent_posts", cached_profile.get("posts", []))
            cached_profile.setdefault("posts_count", len(cached_profile.get("recent_posts", [])))
            return cached_profile
        raise LookupError(f"No cached profile for {username}")

    async def fetch_recent_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        profile = await self.fetch_profile(username)
        return list(profile.get("posts", []))[:limit]

    async def fetch_engagement_metrics(self, username: str) -> Dict[str, Any]:
        profile = await self.fetch_profile(username)
        return dict(profile.get("engagement_metrics", {}))

    async def fetch_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        return await self.fetch_recent_posts(username, limit=limit)

    async def fetch_engagement(self, username: str) -> Dict[str, Any]:
        return await self.fetch_engagement_metrics(username)