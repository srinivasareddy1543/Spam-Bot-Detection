import asyncio
import json
import logging
import os
from typing import Any, Dict, List, Optional

from .base_provider import BaseProvider

try:
    from apify_client import ApifyClient
    APIFY_SDK_AVAILABLE = True
except ImportError:
    APIFY_SDK_AVAILABLE = False

logger = logging.getLogger(__name__)

# PHASE D.7.5: Directory for debug exports
_DEBUG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', '..', 'api', 'datasets'
)

# PHASE D.7.5: Field-mapping table (Apify field → Internal field)
_FIELD_MAPPING = {
    "followersCount":  "followers_count",
    "followsCount":    "following_count",
    "postsCount":      "posts_count",
    "biography":       "bio",
    "username":        "username",
    "fullName":        "full_name",
    "verified":        "verified",
    "isVerified":      "verified (alt)",
    "isBusinessAccount": "is_business_account",
    "profilePicUrl":   "profile_image",
    "latestPosts":     "posts (nested list)",
}

# Fields we must verify are present in Apify response
_REQUIRED_APIFY_FIELDS = [
    "followersCount",
    "followsCount",
    "postsCount",
    "biography",
    "username",
    "fullName",
]


def _export_json(filename: str, data: Any) -> str:
    os.makedirs(_DEBUG_DIR, exist_ok=True)
    path = os.path.join(_DEBUG_DIR, filename)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)
    return path


class InstagramProvider(BaseProvider):
    """Instagram provider backed by the Apify API using SDK."""

    def __init__(self, api_token: Optional[str] = None, actor_id: Optional[str] = None, base_url: Optional[str] = None):
        self.api_token = api_token or os.getenv("APIFY_API_TOKEN") or os.getenv("APIFY_TOKEN") or ""
        self.actor_id = actor_id or os.getenv("APIFY_INSTAGRAM_ACTOR_ID") or "apify/instagram-profile-scraper"
        self.base_url = (base_url or os.getenv("APIFY_BASE_URL", "https://api.apify.com")).rstrip("/")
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

    def _build_url(self, path: str, params: Optional[Dict[str, Any]] = None) -> str:
        from urllib import parse
        query = parse.urlencode({k: v for k, v in (params or {}).items() if v is not None}, doseq=True)
        return f"{self.base_url}{path}" + (f"?{query}" if query else "")

    # ------------------------------------------------------------------
    # PHASE D.7.5 — Deep debug instrumentation
    # ------------------------------------------------------------------
    def _log_debug_header(self, username: str, actor_input: dict) -> None:
        token_preview = self.api_token[:12] + "..." if self.api_token else "MISSING"
        logger.info("=" * 70)
        logger.info("PHASE D.7.5 — Apify Instagram Debug")
        logger.info(f"  actor_id       : {self.actor_id}")
        logger.info(f"  api_token      : {token_preview}")
        logger.info(f"  base_url       : {self.base_url}")
        logger.info(f"  username       : {username}")
        logger.info(f"  actor_input    : {json.dumps(actor_input)}")
        logger.info("=" * 70)

    def _log_run_result(self, run_id: Optional[str], dataset_id: Optional[str]) -> None:
        logger.info(f"  run_id         : {run_id or 'N/A'}")
        logger.info(f"  dataset_id     : {dataset_id or 'N/A'}")

    def _log_field_mapping(self, first_item: dict) -> None:
        logger.info("-" * 70)
        logger.info("PHASE D.7.5 — Field Mapping Table")
        logger.info(f"  {'Apify Field':<35} {'Present':>8}  ->  Internal Field")
        logger.info(f"  {'-'*35} {'-'*8}      {'-'*20}")
        for apify_field, internal_field in _FIELD_MAPPING.items():
            present = "✓" if apify_field in first_item and first_item[apify_field] not in (None, "", []) else "✗"
            logger.info(f"  {apify_field:<35} {present:>8}      {internal_field}")
        logger.info("-" * 70)

    def _verify_required_fields(self, first_item: dict) -> dict:
        logger.info("PHASE D.7.5 — Required Field Verification")
        results = {}
        for field in _REQUIRED_APIFY_FIELDS:
            val = first_item.get(field)
            present = val not in (None, "", [])
            results[field] = {"present": present, "value": val}
            status = "PASS ✓" if present else "FAIL ✗"
            logger.info(f"  {field:<35} {status}   value={repr(val)[:60]}")
        logger.info("-" * 70)
        return results

    def _run_actor_once(self, username: str) -> Dict[str, Any]:
        self._ensure_token()
        normalized = self._normalize_username(username)

        actor_input = {
            "usernames": [normalized],
            "resultsLimit": 1,
        }

        # --- Log everything before hitting Apify ---
        self._log_debug_header(normalized, actor_input)

        run_id = None
        dataset_id = None
        items: List[Any] = []

        if APIFY_SDK_AVAILABLE and self.client:
            # ---- SDK path (apify-client v3) ----
            # Run is a Pydantic model: access fields as attributes, not .get()
            # DatasetItemsPage is a dataclass: .items is a plain list attribute
            actor_url = f"https://api.apify.com/v2/acts/{self.actor_id}/runs"
            logger.info(f"  api_url        : {actor_url}  (via SDK v3)")

            run = self.client.actor(self.actor_id).call(run_input=actor_input)

            if run is None:
                logger.error("PHASE D.7.5: actor.call() returned None — actor may have timed out or failed.")
                raise RuntimeError("Apify actor.call() returned None — run may have failed or timed out.")

            # v3: Run is a Pydantic model with snake_case field names
            run_id     = getattr(run, 'id', None)
            dataset_id = getattr(run, 'default_dataset_id', None)

            self._log_run_result(run_id, dataset_id)

            if not dataset_id:
                logger.error(f"PHASE D.7.5: Apify run returned no dataset_id. run_id={run_id}")
                raise RuntimeError("Apify run completed without a dataset id.")

            # v3: list_items() returns a DatasetItemsPage dataclass with .items list
            page = self.client.dataset(dataset_id).list_items()
            items = list(page.items) if page and page.items else []

        else:
            # ---- HTTP fallback path ----
            from urllib import parse, request as urllib_request

            # Apify REST API requires '~' separator for actor IDs with owner prefix
            # e.g. "apify/instagram-profile-scraper" → "apify~instagram-profile-scraper"
            rest_actor_id = self.actor_id.replace("/", "~")
            run_url = self._build_url(
                f"/v2/acts/{rest_actor_id}/runs",
                {"token": self.api_token, "waitForFinish": "120"},
            )
            logger.info(f"  api_url        : {run_url.split('?')[0]}  (HTTP, token hidden)")

            req = urllib_request.Request(
                run_url,
                data=json.dumps(actor_input).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib_request.urlopen(req, timeout=60) as resp:
                raw_body = resp.read().decode("utf-8")
                payload  = json.loads(raw_body or "{}")

            run_id = (
                payload.get("id")
                or payload.get("data", {}).get("id")
            )
            dataset_id = (
                payload.get("defaultDatasetId")
                or payload.get("data", {}).get("defaultDatasetId")
            )
            self._log_run_result(run_id, dataset_id)

            if not dataset_id:
                logger.error("PHASE D.7.5: HTTP run payload missing dataset_id.")
                logger.error(f"  raw_response   : {raw_body[:500]}")
                raise RuntimeError("Apify run completed without a dataset id.")

            items_url = self._build_url(
                f"/v2/datasets/{dataset_id}/items",
                {"token": self.api_token, "clean": "true", "format": "json"},
            )
            with urllib_request.urlopen(
                urllib_request.Request(items_url, headers={"Accept": "application/json"}),
                timeout=60
            ) as resp:
                raw_items = resp.read().decode("utf-8")
                items = json.loads(raw_items) if raw_items else []

        # ---- PHASE D.7.5: Debug exports ----
        logger.info(f"  items_returned : {len(items)}")

        first_item: dict = items[0] if items and isinstance(items[0], dict) else {}

        # 1. Export full raw dataset item
        raw_path = _export_json("instagram_raw_response.json", {
            "actor_id":   self.actor_id,
            "run_id":     run_id,
            "dataset_id": dataset_id,
            "actor_input": actor_input,
            "items_count": len(items),
            "items":       items,
        })
        logger.info(f"  Exported instagram_raw_response.json → {raw_path}")

        # 2. Log field-mapping table
        self._log_field_mapping(first_item)

        # 3. Verify required fields
        field_verification = self._verify_required_fields(first_item)

        # 4. Export full debug JSON
        debug_payload = {
            "phase": "D.7.5",
            "actor_id":   self.actor_id,
            "api_token_preview": (self.api_token[:12] + "...") if self.api_token else "MISSING",
            "base_url":   self.base_url,
            "actor_input": actor_input,
            "run_id":     run_id,
            "dataset_id": dataset_id,
            "items_count": len(items),
            "field_mapping": _FIELD_MAPPING,
            "field_verification": field_verification,
            "first_item_keys": list(first_item.keys()),
            "first_item_preview": {k: str(v)[:200] for k, v in first_item.items()},
        }
        debug_path = _export_json("instagram_provider_debug.json", debug_payload)
        logger.info(f"  Exported instagram_provider_debug.json → {debug_path}")
        logger.info("=" * 70)

        return {"dataset_id": dataset_id, "run_id": run_id, "items": items}

    # ------------------------------------------------------------------

    def _load_payload(self, username: str) -> Dict[str, Any]:
        normalized = self._normalize_username(username)
        if normalized in self._latest_payloads:
            logger.info(f"PHASE D.7.5: In-memory cache hit for @{normalized} (no Apify call made)")
            return self._latest_payloads[normalized]

        payload = self._run_actor_once(normalized)
        self._latest_payloads[normalized] = payload
        return payload

    @staticmethod
    def _first_present(data: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
        for key in keys:
            value = data.get(key)
            if value not in (None, "", []):
                return value
        return default

    def _extract_profile(self, username: str, items: List[Dict[str, Any]]) -> Dict[str, Any]:
        data = items[0] if items else {}
        normalized = self._normalize_username(username)
        bio = self._first_present(data, ["biography", "bio", "description"], "")
        recent_posts = self._extract_posts(items)
        followers = self._first_present(data, ["followersCount", "followers", "edge_followed_by.count"], 0)
        following = self._first_present(data, ["followsCount", "followingCount", "edge_follow.count"], 0)
        posts_count = self._first_present(data, ["postsCount", "posts_count", "edge_owner_to_timeline_media.count"], len(recent_posts))
        verified = self._first_present(data, ["verified", "isVerified"], False)
        is_business_account = self._first_present(data, ["isBusinessAccount"], False)
        full_name = self._first_present(data, ["fullName", "full_name"], "")

        return {
            "platform": "instagram",
            "username": self._first_present(data, ["username", "userName", "handle"], normalized),
            "full_name": str(full_name or ""),
            "followers_count": int(followers or 0),
            "following_count": int(following or 0),
            "posts_count": int(posts_count or len(recent_posts)),
            "statuses_count": int(posts_count or len(recent_posts)),
            "verified": bool(verified),
            "is_business_account": bool(is_business_account),
            "bio": str(bio or ""),
            "account_created_at": self._first_present(data, ["createdAt", "created_at"], ""),
            "profile_image": self._first_present(data, ["profilePicUrl", "profile_pic_url", "profilePicture"], ""),
            "source": "instagram_apify",
            "profile_source": "instagram_apify",
            "posts_source": "instagram_apify",
            "recent_posts": recent_posts,
            "posts": recent_posts,
        }

    def _extract_posts(self, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        posts: List[Dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            media_items = item.get("latestPosts") or item.get("posts") or item.get("latestPostsData") or []
            if isinstance(media_items, dict):
                media_items = media_items.get("items", [])
            if isinstance(media_items, list) and media_items:
                for media in media_items:
                    if not isinstance(media, dict):
                        continue
                    caption = media.get("caption") or media.get("text") or media.get("title") or ""
                    posts.append({
                        "id": media.get("id", ""),
                        "text": caption,
                        "created_at": media.get("timestamp") or media.get("createdAt") or media.get("takenAt") or "",
                        "likes": int(media.get("likesCount") or media.get("likes") or 0),
                        "retweets": 0,
                        "replies": int(media.get("commentsCount") or media.get("comments") or 0),
                        "quotes": 0,
                        "views": int(media.get("videoViewCount") or media.get("views") or 0),
                        "url": media.get("url") or media.get("postUrl") or "",
                        "author_username": self._normalize_username(item.get("username") or item.get("handle") or ""),
                        "source": "apify",
                    })
            elif item.get("caption") or item.get("text"):
                posts.append({
                    "id": item.get("id", ""),
                    "text": item.get("caption") or item.get("text") or "",
                    "created_at": item.get("timestamp") or item.get("createdAt") or "",
                    "likes": int(item.get("likesCount") or item.get("likes") or 0),
                    "retweets": 0,
                    "replies": int(item.get("commentsCount") or item.get("comments") or 0),
                    "quotes": 0,
                    "views": int(item.get("videoViewCount") or item.get("views") or 0),
                    "url": item.get("url") or "",
                    "author_username": self._normalize_username(item.get("username") or ""),
                    "source": "apify",
                })

        return posts

    async def fetch_profile(self, username: str) -> Dict[str, Any]:
        payload = await asyncio.to_thread(self._load_payload, username)
        items = payload.get("items", [])
        return self._extract_profile(username, items)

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
                "source": "apify",
            }

        followers = max(int(profile.get("followers_count", 0) or 0), 1)
        avg_likes = sum(int(p.get("likes", 0)) for p in posts) / len(posts)
        avg_views = sum(int(p.get("views", 0)) for p in posts) / len(posts)
        engagement_ratio = avg_likes / followers
        return {
            "avg_likes_per_post": round(avg_likes, 3),
            "avg_retweets_per_post": 0.0,
            "avg_replies_per_post": 0.0,
            "avg_quotes_per_post": 0.0,
            "avg_views_per_post": round(avg_views, 3),
            "engagement_ratio": round(engagement_ratio, 6),
            "sample_size": len(posts),
            "source": "apify",
        }

    async def fetch_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        return await self.fetch_recent_posts(username, limit=limit)

    async def fetch_engagement(self, username: str) -> Dict[str, Any]:
        return await self.fetch_engagement_metrics(username)
