import time
from typing import Dict, Any, Optional

class LiveCache:
    """In-memory TTL cache to prevent repeated scraping of the same profile."""
    
    def __init__(self, ttl_seconds: int = 3600):
        self.ttl = ttl_seconds
        self._store = {}
        
    def get(self, key: str) -> Optional[Dict[str, Any]]:
        if key in self._store:
            entry = self._store[key]
            if time.time() - entry["timestamp"] < self.ttl:
                return entry["data"]
            else:
                # Expired
                del self._store[key]
        return None
        
    def set(self, key: str, data: Dict[str, Any]):
        self._store[key] = {
            "timestamp": time.time(),
            "data": data
        }

# Global cache instance
profile_cache = LiveCache()
