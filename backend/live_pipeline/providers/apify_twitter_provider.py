import asyncio
import json
import os
import logging
from typing import Any, Dict, List, Optional
from .base_provider import BaseProvider

try:
    from apify_client import ApifyClient
    APIFY_SDK_AVAILABLE = True
except ImportError:
    APIFY_SDK_AVAILABLE = False

logger = logging.getLogger(__name__)

class ApifyTwitterProvider(BaseProvider):
    """Twitter provider backed by the Apify API using the cryptosignals/twitter-scraper actor."""

    def __init__(self, api_token: Optional[str] = None, actor_id: Optional[str] = None):
        self.api_token = api_token or os.getenv("APIFY_API_TOKEN") or ""
        self.actor_id = actor_id or os.getenv("APIFY_TWITTER_ACTOR_ID") or "cryptosignals/twitter-scraper"
        self._latest_payloads: Dict[str, Dict[str, Any]] = {}
        
        if APIFY_SDK_AVAILABLE:
            self.client = ApifyClient(self.api_token)
        else:
            self.client = None

    @staticmethod
    def _normalize_username(username: str) -> str:
        return username.strip().lstrip("@").strip()

    def _ensure_token(self) -> None:
        if not self.api_token:
            raise PermissionError("APIFY_API_TOKEN is missing. Set it in backend/.env or the environment.")

    def _run_actor_once(self, username: str) -> Dict[str, Any]:
        self._ensure_token()
        normalized = self._normalize_username(username)

        actor_input = {
            "username": normalized,
            "action": "profile",
            "maxTweets": 10,
        }

        logger.info(f"Running Apify Twitter Scraper for @{normalized}...")
        import time
        t_start = time.time()
        
        if APIFY_SDK_AVAILABLE and self.client:
            run = self.client.actor(self.actor_id).call(run_input=actor_input)
            if run is None:
                raise RuntimeError("Apify Twitter scraper actor.call() returned None.")
            
            run_id = getattr(run, 'id', None)
            dataset_id = getattr(run, 'default_dataset_id', None)
            
            logger.info(f"Apify run finished. ID: {run_id}, Dataset: {dataset_id}")
            
            if not dataset_id:
                raise RuntimeError("Apify Twitter run completed without a dataset ID.")
                
            page = self.client.dataset(dataset_id).list_items()
            items = list(page.items) if page and page.items else []
        else:
            # Fallback using urllib HTTP requests
            from urllib import parse, request as urllib_request
            
            rest_actor_id = self.actor_id.replace("/", "~")
            run_url = f"https://api.apify.com/v2/acts/{rest_actor_id}/runs?token={self.api_token}&waitForFinish=120"
            
            req = urllib_request.Request(
                run_url,
                data=json.dumps(actor_input).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib_request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8") or "{}")
            
            dataset_id = payload.get("data", {}).get("defaultDatasetId") or payload.get("defaultDatasetId")
            if not dataset_id:
                raise RuntimeError("Apify Twitter HTTP run failed to return dataset ID.")
                
            items_url = f"https://api.apify.com/v2/datasets/{dataset_id}/items?token={self.api_token}&clean=true&format=json"
            with urllib_request.urlopen(
                urllib_request.Request(items_url, headers={"Accept": "application/json"}),
                timeout=60
            ) as resp:
                items = json.loads(resp.read().decode("utf-8") or "[]")

        t_end = time.time()
        run_duration_ms = int((t_end - t_start) * 1000)
        logger.info(f"Apify Twitter Scraper returned {len(items)} items in {run_duration_ms}ms.")
        return {"items": items, "dataset_items": len(items), "run_duration_ms": run_duration_ms}

    def _load_payload(self, username: str) -> Dict[str, Any]:
        normalized = self._normalize_username(username)
        if normalized in self._latest_payloads:
            logger.info(f"Cache hit for Twitter @{normalized} (no Apify call made)")
            return self._latest_payloads[normalized]

        payload = self._run_actor_once(normalized)
        self._latest_payloads[normalized] = payload
        return payload

    def _extract_profile(self, username: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        normalized = self._normalize_username(username)
        
        # Profile is the first item in the list returned by the actor
        profile_data = items[0] if items else {}
        
        followers = profile_data.get("followers", 0)
        following = profile_data.get("following", 0)
        tweets_count = profile_data.get("tweets_count", 0)
        verified = profile_data.get("verified", False)
        bio = profile_data.get("bio", "")
        name = profile_data.get("name", "")
        profile_image = profile_data.get("profile_image", "")
        joined = profile_data.get("joined", "")

        recent_posts = self._extract_posts(items)

        return {
            "platform": "twitter",
            "username": profile_data.get("username", normalized),
            "full_name": name,
            "followers_count": int(followers or 0),
            "following_count": int(following or 0),
            "posts_count": int(tweets_count or len(recent_posts)),
            "statuses_count": int(tweets_count or len(recent_posts)),
            "verified": bool(verified),
            "bio": str(bio or ""),
            "account_created_at": joined,
            "profile_image": profile_image,
            "source": "twitter_apify",
            "profile_source": "twitter_apify",
            "posts_source": "twitter_apify",
            "recent_posts": recent_posts,
            "posts": recent_posts,
        }

    def _extract_posts(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        posts: List[Dict[str, Any]] = []
        if len(items) <= 1:
            return posts
            
        # All items after the first (index 0) are tweets
        for item in items[1:]:
            if not isinstance(item, dict):
                continue
            
            tweet_text = item.get("tweet_text") or item.get("text") or ""
            likes = item.get("likes", 0)
            retweets = item.get("retweets", 0)
            replies = item.get("replies", 0)
            quotes = item.get("quotes", 0)
            views = item.get("views", 0)
            created_at = item.get("created_at") or ""
            tweet_id = item.get("tweet_id") or ""
            tweet_url = item.get("tweet_url") or ""
            user_handle = item.get("user_handle") or ""

            posts.append({
                "id": tweet_id,
                "text": tweet_text,
                "created_at": created_at,
                "likes": int(likes or 0),
                "retweets": int(retweets or 0),
                "replies": int(replies or 0),
                "quotes": int(quotes or 0),
                "views": int(views or 0),
                "url": tweet_url,
                "author_username": user_handle,
                "source": "twitter_apify",
            })
        return posts

    async def fetch_profile(self, username: str) -> Dict[str, Any]:
        payload = await asyncio.to_thread(self._load_payload, username)
        items = payload.get("items", [])
        dataset_items = payload.get("dataset_items", len(items))
        run_duration_ms = payload.get("run_duration_ms", 0)

        profile_data = self._extract_profile(username, items)
        profile_data["dataset_items"] = dataset_items
        profile_data["run_duration_ms"] = run_duration_ms
        return profile_data

    async def fetch_all(self, username: str) -> Dict[str, Any]:
        profile = await self.fetch_profile(username)
        payload = await super().fetch_all(username)
        payload["dataset_items"] = profile.get("dataset_items", 0)
        payload["run_duration_ms"] = profile.get("run_duration_ms", 0)
        return payload

    async def fetch_recent_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        payload = await asyncio.to_thread(self._load_payload, username)
        items = payload.get("items", [])
        profile = self._extract_profile(username, items)
        posts = profile.get("recent_posts", [])
        return list(posts)[:limit]

    async def fetch_engagement_metrics(self, username: str) -> Dict[str, Any]:
        profile = await self.fetch_profile(username)
        posts = await self.fetch_recent_posts(username)
        if not posts:
            return {
                "avg_likes_per_post": 0.0,
                "avg_retweets_per_post": 0.0,
                "avg_replies_per_post": 0.0,
                "avg_quotes_per_post": 0.0,
                "avg_views_per_post": 0.0,
                "engagement_ratio": 0.0,
                "sample_size": 0,
                "source": "twitter_apify",
            }

        followers = max(int(profile.get("followers_count", 0) or 0), 1)
        post_count = len(posts)
        avg_likes = sum(int(p.get("likes", 0)) for p in posts) / post_count
        avg_retweets = sum(int(p.get("retweets", 0)) for p in posts) / post_count
        avg_replies = sum(int(p.get("replies", 0)) for p in posts) / post_count
        avg_quotes = sum(int(p.get("quotes", 0)) for p in posts) / post_count
        avg_views = sum(int(p.get("views", 0)) for p in posts) / post_count
        
        engagement_ratio = (avg_likes + avg_retweets + avg_replies + avg_quotes) / followers
        
        return {
            "avg_likes_per_post": round(avg_likes, 3),
            "avg_retweets_per_post": round(avg_retweets, 3),
            "avg_replies_per_post": round(avg_replies, 3),
            "avg_quotes_per_post": round(avg_quotes, 3),
            "avg_views_per_post": round(avg_views, 3),
            "engagement_ratio": round(engagement_ratio, 6),
            "sample_size": post_count,
            "source": "twitter_apify",
        }

    async def fetch_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        return await self.fetch_recent_posts(username, limit=limit)

    async def fetch_engagement(self, username: str) -> Dict[str, Any]:
        return await self.fetch_engagement_metrics(username)
