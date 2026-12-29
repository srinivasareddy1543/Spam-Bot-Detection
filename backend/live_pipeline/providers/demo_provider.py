import json
import os
import asyncio
from typing import Dict, List, Any
from .base_provider import BaseProvider

class DemoProvider(BaseProvider):
    """Fallback provider serving offline demo payloads."""
    
    def __init__(self):
        # Determine paths dynamically
        current_dir = os.path.dirname(os.path.abspath(__file__))
        self.samples_path = os.path.join(current_dir, '..', 'demo_profiles', 'samples.json')
        
    async def _load_samples(self):
        try:
            with open(self.samples_path, 'r') as f:
                return json.load(f)
        except Exception:
            return {}
            
    async def fetch_profile(self, username: str) -> Dict[str, Any]:
        await asyncio.sleep(0.05) # Minimal demo latency
        samples = await self._load_samples()
        
        # Strip @ if present
        uname = username.lstrip('@')
        data = samples.get(uname)
        
        if data:
            raw = data.get("raw_features", {})
            return {
                "platform": data.get("platform", "twitter"),
                "username": uname,
                "followers_count": raw.get("followers_count", 0),
                "following_count": raw.get("following_count", 0),
                "posts_count": raw.get("tweet_count", 0),
                "statuses_count": raw.get("tweet_count", 0),
                "verified": raw.get("is_verified", False),
                "bio": raw.get("description", ""),
                "account_created_at": "2015-01-01T00:00:00Z",
                "profile_image": "https://example.com/avatar.png",
                "source": "demo_fallback",
                "profile_source": "demo_fallback",
                "posts_source": "demo_fallback",
                "recent_posts": []
            }
        
        # Generic fallback if username not in samples
        return {
            "platform": "unknown",
            "username": uname,
            "followers_count": 50,
            "following_count": 50,
            "posts_count": 5,
            "statuses_count": 5,
            "verified": False,
            "bio": "Offline demo user",
            "source": "demo_fallback",
            "profile_source": "demo_fallback",
            "posts_source": "demo_fallback",
            "recent_posts": []
        }
        
    async def fetch_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        await asyncio.sleep(0.05)
        # Mock generic posts
        return [
            {"text": f"This is a mocked post {i} for demo fallback.", "created_at": "2026-05-28T00:00:00Z", "retweets": 1, "likes": 5}
            for i in range(min(limit, 5))
        ]
        
    async def fetch_engagement(self, username: str) -> Dict[str, Any]:
        await asyncio.sleep(0.02)
        return {
            "avg_likes_per_post": 5.0,
            "avg_retweets_per_post": 1.0,
            "engagement_ratio": 0.05
        }
