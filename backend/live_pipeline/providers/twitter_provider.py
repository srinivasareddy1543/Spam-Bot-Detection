from .twitterapi_provider import TwitterAPIProvider


class TwitterProvider(TwitterAPIProvider):
    """Compatibility wrapper for the Twitter/X provider layer."""

    def __init__(self, api_key: str = None):
        super().__init__(api_key=api_key)
