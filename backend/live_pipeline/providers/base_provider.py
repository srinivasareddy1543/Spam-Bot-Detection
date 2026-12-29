from abc import ABC, abstractmethod
from typing import Dict, List, Any

class BaseProvider(ABC):
    """Abstract base class for all social media data providers."""
    
    @abstractmethod
    async def fetch_profile(self, username: str) -> Dict[str, Any]:
        """Fetches core profile metadata."""
        pass
        
    @abstractmethod
    async def fetch_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Fetches recent posts/tweets."""
        pass

    async def fetch_recent_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Compatibility wrapper for providers that expose recent post fetches."""
        return await self.fetch_posts(username, limit=limit)
        
    @abstractmethod
    async def fetch_engagement(self, username: str) -> Dict[str, Any]:
        """Fetches aggregate engagement metrics."""
        pass

    async def fetch_engagement_metrics(self, username: str) -> Dict[str, Any]:
        """Compatibility wrapper for providers that expose engagement metrics."""
        return await self.fetch_engagement(username)
        
    async def fetch_all(self, username: str) -> Dict[str, Any]:
        """Orchestrates all fetches into the standardized schema."""
        profile = await self.fetch_profile(username)
        posts = await self.fetch_recent_posts(username)
        engagement = await self.fetch_engagement_metrics(username)

        recent_posts = list(posts or profile.get("recent_posts", []) or profile.get("posts", []))
        posts_count = profile.get("posts_count")
        if posts_count is None:
            posts_count = len(recent_posts)
        
        return {
            "platform": profile.get("platform", "unknown"),
            "username": profile.get("username", username),
            "followers_count": profile.get("followers_count", 0),
            "following_count": profile.get("following_count", 0),
            "posts_count": posts_count,
            "statuses_count": profile.get("statuses_count", posts_count),
            "verified": profile.get("verified", False),
            "bio": profile.get("bio", ""),
            "recent_posts": recent_posts,
            "posts": recent_posts,
            "engagement_metrics": engagement,
            "account_created_at": profile.get("account_created_at", ""),
            "profile_image": profile.get("profile_image", ""),
            "source": profile.get("source", "unknown")
        }
