import asyncio
import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import parse, request, error

from .base_provider import BaseProvider

logger = logging.getLogger(__name__)


class TwitterAPIProvider(BaseProvider):
    """Production TwitterAPI.io provider with retries, timeouts, and health checks."""

    _rate_lock = threading.Lock()
    _log_lock = threading.Lock()
    _last_request_monotonic = 0.0
    _min_request_interval_seconds = 5.0
    _log_path = Path(__file__).resolve().parents[1] / "logs" / "provider_requests.log"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: float = 10.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 5.0,
    ):
        self.base_url = (base_url or os.getenv("TWITTERAPI_IO_BASE_URL", "https://api.twitterapi.io")).rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.api_key = api_key or os.getenv("TWITTERAPI_IO_KEY") or self._load_key_from_env_file()
        self._log_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_key_from_env_file(self) -> str:
        backend_root = Path(__file__).resolve().parents[2]
        env_path = backend_root / ".env"
        if not env_path.exists():
            return ""

        try:
            for line in env_path.read_text(encoding="utf-8").splitlines():
                cleaned = line.strip()
                if not cleaned or cleaned.startswith("#") or "=" not in cleaned:
                    continue
                key, value = cleaned.split("=", 1)
                if key.strip() == "TWITTERAPI_IO_KEY":
                    return value.strip().strip('"').strip("'")
        except Exception as exc:
            logger.warning("Unable to read TWITTERAPI_IO_KEY from .env: %s", exc)
        return ""

    @staticmethod
    def _normalize_username(username: str) -> str:
        return username.strip().lstrip("@").strip()

    def _ensure_api_key(self) -> None:
        if not self.api_key:
            raise PermissionError("TWITTERAPI_IO_KEY is missing. Set it in backend/.env or the environment.")

    def _build_url(self, path: str, params: Optional[Dict[str, Any]] = None) -> str:
        query = parse.urlencode({k: v for k, v in (params or {}).items() if v is not None}, doseq=True)
        return f"{self.base_url}{path}" + (f"?{query}" if query else "")

    def _sleep_with_rate_limit(self) -> float:
        with self._rate_lock:
            now = time.monotonic()
            earliest = max(self._last_request_monotonic + self._min_request_interval_seconds, now)
            wait_time = max(0.0, earliest - now)
            self._last_request_monotonic = earliest
        if wait_time > 0:
            time.sleep(wait_time)
        return wait_time

    @staticmethod
    def _parse_retry_after(headers: Dict[str, Any]) -> Optional[float]:
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is None:
            return None
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            return None

    def _write_request_log(self, request_timestamp: float, response_status: Any, retry_count: int, wait_time: float, url: str) -> None:
        payload = {
            "request_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(request_timestamp)),
            "response_status": response_status,
            "retry_count": retry_count,
            "wait_time": round(float(wait_time), 3),
            "url": url,
        }
        with self._log_lock:
            with self._log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _request_json_once(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
    ) -> tuple[Dict[str, Any], Dict[str, Any], int, float, str]:
        self._ensure_api_key()
        url = self._build_url(path, params)
        headers = {
            "X-API-Key": self.api_key,
            "Accept": "application/json",
        }

        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")

        req = request.Request(url, data=data, headers=headers, method=method.upper())

        request_timestamp = time.time()
        wait_time = self._sleep_with_rate_limit()

        with request.urlopen(req, timeout=self.timeout_seconds) as resp:
            status = getattr(resp, "status", None) or resp.getcode()
            response_headers = dict(resp.getheaders())
            raw = resp.read().decode("utf-8")
            payload = json.loads(raw) if raw else {}
            self._write_request_log(request_timestamp, status, 0, wait_time, url)
            return payload, response_headers, status, wait_time, url

    def _request_json_with_retry(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                payload, _, _, _, _ = self._request_json_once(method, path, params=params, body=body)
                return payload
            except error.HTTPError as exc:
                last_error = exc
                status = getattr(exc, "code", None)
                response_headers = dict(getattr(exc, "headers", {}) or {})
                payload = {}
                try:
                    payload = json.loads(exc.read().decode("utf-8")) if exc.fp else {}
                except Exception:
                    payload = {}

                retry_after = self._parse_retry_after(response_headers)
                default_wait = min(self.retry_backoff_seconds * (2 ** attempt), 20.0)
                wait_time = retry_after if retry_after is not None else default_wait
                should_retry = status in {429, 500, 502, 503, 504} and attempt < self.max_retries
                self._write_request_log(time.time(), status, attempt + 1, wait_time if should_retry else 0.0, self._build_url(path, params))
                if should_retry:
                    time.sleep(wait_time)
                    continue

                message = payload.get("message") or payload.get("msg") or str(exc)
                raise RuntimeError(f"TwitterAPI.io request failed ({status}): {message}") from exc
            except (error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    wait_time = min(self.retry_backoff_seconds * (2 ** attempt), 20.0)
                    self._write_request_log(time.time(), "retryable_error", attempt + 1, wait_time, self._build_url(path, params))
                    time.sleep(wait_time)
                    continue
                raise RuntimeError(f"TwitterAPI.io request failed: {exc}") from exc

        if last_error is not None:
            raise RuntimeError(f"TwitterAPI.io request failed: {last_error}") from last_error
        raise RuntimeError("TwitterAPI.io request failed unexpectedly.")

    @staticmethod
    def _unwrap_response(payload: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(payload, dict):
            if isinstance(payload.get("data"), dict):
                return payload["data"]
            if isinstance(payload.get("user"), dict):
                return payload["user"]
        return payload if isinstance(payload, dict) else {}

    @staticmethod
    def _to_int(value: Any, default: int = 0) -> int:
        try:
            if value in (None, ""):
                return default
            return int(value)
        except (TypeError, ValueError):
            return default

    def _normalize_profile(self, username: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = self._unwrap_response(payload)
        normalized_username = self._normalize_username(username)
        bio = (
            data.get("description")
            or data.get("profile_bio", {}).get("description")
            or data.get("about_profile", {}).get("description")
            or ""
        )

        return {
            "platform": "twitter",
            "username": data.get("userName") or data.get("screen_name") or normalized_username,
            "followers_count": self._to_int(data.get("followers"), self._to_int(data.get("followers_count"))),
            "following_count": self._to_int(data.get("following"), self._to_int(data.get("following_count"))),
            "posts_count": self._to_int(data.get("statusesCount"), self._to_int(data.get("statuses_count"))),
            "statuses_count": self._to_int(data.get("statusesCount"), self._to_int(data.get("statuses_count"))),
            "verified": bool(data.get("isBlueVerified") or data.get("isVerified") or data.get("verifiedType")),
            "bio": bio,
            "account_created_at": data.get("createdAt") or data.get("created_at") or data.get("account_created_at", ""),
            "profile_image": data.get("profilePicture") or data.get("profile_image") or "",
            "source": "twitterapi_io",
            "recent_posts": [],
        }

    def _normalize_post(self, post: Dict[str, Any]) -> Dict[str, Any]:
        author = post.get("author") or {}
        return {
            "id": post.get("id", ""),
            "text": post.get("text", ""),
            "created_at": post.get("createdAt") or post.get("created_at") or "",
            "likes": self._to_int(post.get("likeCount") or post.get("likes")),
            "retweets": self._to_int(post.get("retweetCount") or post.get("retweets")),
            "replies": self._to_int(post.get("replyCount") or post.get("replies")),
            "quotes": self._to_int(post.get("quoteCount") or post.get("quotes")),
            "views": self._to_int(post.get("viewCount") or post.get("views")),
            "url": post.get("url", ""),
            "author_username": author.get("userName") or author.get("screen_name") or "",
            "source": "twitterapi_io",
        }

    async def fetch_profile(self, username: str) -> Dict[str, Any]:
        normalized_username = self._normalize_username(username)
        payload = await asyncio.to_thread(
            self._request_json_with_retry,
            "GET",
            "/twitter/user/info",
            {"userName": normalized_username},
        )
        return self._normalize_profile(normalized_username, payload)

    async def fetch_recent_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        normalized_username = self._normalize_username(username)
        payload = await asyncio.to_thread(
            self._request_json_with_retry,
            "GET",
            "/twitter/user/last_tweets",
            {
                "userName": normalized_username,
                "count": max(1, min(int(limit), 20)),
                "includeReplies": False,
            },
        )

        tweets = payload.get("tweets") or []
        if not isinstance(tweets, list):
            return []
        return [self._normalize_post(tweet) for tweet in tweets][:limit]

    async def fetch_engagement_metrics(self, username: str) -> Dict[str, Any]:
        profile = await self.fetch_profile(username)
        posts = await self.fetch_recent_posts(username)

        post_count = len(posts)
        total_likes = sum(post["likes"] for post in posts)
        total_retweets = sum(post["retweets"] for post in posts)
        total_replies = sum(post["replies"] for post in posts)
        total_quotes = sum(post["quotes"] for post in posts)
        total_views = sum(post["views"] for post in posts)
        followers = max(profile.get("followers_count", 0), 1)

        if post_count == 0:
            return {
                "avg_likes_per_post": 0.0,
                "avg_retweets_per_post": 0.0,
                "avg_replies_per_post": 0.0,
                "avg_quotes_per_post": 0.0,
                "avg_views_per_post": 0.0,
                "engagement_ratio": 0.0,
                "sample_size": 0,
                "source": "twitterapi_io",
            }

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
            "source": "twitterapi_io",
        }

    async def fetch_posts(self, username: str, limit: int = 10) -> List[Dict[str, Any]]:
        return await self.fetch_recent_posts(username, limit=limit)

    async def fetch_engagement(self, username: str) -> Dict[str, Any]:
        return await self.fetch_engagement_metrics(username)

    async def health_check(self) -> Dict[str, Any]:
        started = time.time()
        try:
            payload = await asyncio.to_thread(self._request_json_with_retry, "GET", "/oapi/my/info")
            latency_ms = round((time.time() - started) * 1000, 1)
            return {
                "healthy": True,
                "provider": "twitterapi_io",
                "api_key_configured": bool(self.api_key),
                "latency_ms": latency_ms,
                "credits": payload.get("recharge_credits"),
                "source": "twitterapi_io",
            }
        except Exception as exc:
            latency_ms = round((time.time() - started) * 1000, 1)
            return {
                "healthy": False,
                "provider": "twitterapi_io",
                "api_key_configured": bool(self.api_key),
                "latency_ms": latency_ms,
                "error": str(exc),
                "source": "twitterapi_io",
            }

    async def check_health(self) -> Dict[str, Any]:
        return await self.health_check()