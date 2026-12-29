import logging
from typing import Any, Dict, List, Tuple

from .twitter_provider import TwitterProvider
from .apify_twitter_provider import ApifyTwitterProvider
from .instagram_provider import InstagramProvider
from .cache_provider import CacheProvider
from .demo_provider import DemoProvider

logger = logging.getLogger(__name__)


class ProviderRegistry:
    """Resolves a platform to the correct provider chain."""

    def __init__(self):
        self.twitter = TwitterProvider()
        self.apify_twitter = ApifyTwitterProvider()
        self.instagram = InstagramProvider()
        self.cache_twitter = CacheProvider(platform="twitter")
        self.cache_instagram = CacheProvider(platform="instagram")
        self.cache = self.cache_twitter
        self.demo = DemoProvider()

    @staticmethod
    def _provider_label(name: str, platform: str) -> str:
        if name == 'cache':
            return 'instagram_cache' if platform.lower() == 'instagram' else 'twitter_cache'
        return {
            'twitter_apify': 'twitter_apify',
            'twitter':       'twitterapi_io',
            'instagram':     'instagram_apify',
            'demo':          'demo_fallback',
        }.get(name, name)

    @staticmethod
    def _has_posts(data: Dict[str, Any]) -> bool:
        posts = data.get('recent_posts') or data.get('posts') or []
        return bool(posts)

    def _chain(self, platform: str) -> List[Tuple[str, Any]]:
        # PHASE D.7.4: Instagram NEVER falls back to DemoProvider
        if (platform or '').lower() == 'instagram':
            return [('instagram', self.instagram), ('cache', self.cache_instagram)]
        # Twitter chain order: ApifyTwitterProvider -> TwitterAPIProvider -> CacheProvider -> DemoProvider
        return [
            ('twitter_apify', self.apify_twitter),
            ('twitter', self.twitter),
            ('cache', self.cache_twitter),
            ('demo', self.demo)
        ]

    async def fetch(self, platform: str, username: str) -> Dict[str, Any]:
        last_error: Exception | None = None
        normalized = username.lstrip('@').strip()
        is_instagram = (platform or '').lower() == 'instagram'
        provider_errors: List[Tuple[str, str]] = []

        for name, provider in self._chain(platform):
            try:
                payload = await provider.fetch_all(normalized)
                payload = dict(payload)
                payload['platform'] = (
                    platform or payload.get('platform') or
                    ('instagram' if name == 'instagram' else 'twitter')
                ).lower()
                label = self._provider_label(name, platform)
                payload['profile_source'] = label
                payload['posts_source']   = label
                payload['source']         = label

                # For Instagram, don't require posts (private profiles may have no posts visible)
                if name in {'twitter', 'twitter_apify'} and not self._has_posts(payload):
                    logger.warning(
                        "%s returned no posts for %s; trying next fallback.", name, normalized
                    )
                    continue
                return payload
            except Exception as exc:
                last_error = exc
                provider_errors.append((name, f"{type(exc).__name__}: {exc}"))
                logger.warning("%s provider failed for %s: %s", name, normalized, exc)
                continue

        # --- PHASE D.7.4: Instagram STRICT MODE — no demo fallback ---
        if is_instagram:
            # Prefer the FIRST (primary) provider's error — it is usually the meaningful
            # root cause (APIFY_API_TOKEN missing, network error, rate limit, etc.)
            # instead of the cache-miss error from the last fallback.
            primary_error = None
            for pname, perr in provider_errors:
                if pname != 'cache':
                    primary_error = perr
                    break
            if primary_error is None and provider_errors:
                primary_error = provider_errors[0][1]
            error_msg_parts = [f"Real Instagram data unavailable for @{normalized}"]
            if primary_error:
                error_msg_parts.append(f"Primary cause: {primary_error}")
            if len(provider_errors) > 1:
                extra = [f"{n} -> {e}" for n, e in provider_errors[1:]]
                error_msg_parts.append("Additional attempts: " + " | ".join(extra))
            error_msg = "\n".join(error_msg_parts)
            logger.error("PHASE D.7.4: %s", error_msg)
            raise RuntimeError(error_msg)

        # --- Twitter: demo fallback still allowed ---
        if last_error is not None:
            logger.warning("All Twitter providers failed for %s; returning demo fallback.", normalized)
        payload = await self.demo.fetch_all(normalized)
        payload = dict(payload)
        payload['platform']       = (platform or payload.get('platform') or 'unknown').lower()
        payload['profile_source'] = 'demo_fallback'
        payload['posts_source']   = 'demo_fallback'
        payload['source']         = 'demo_fallback'
        return payload
