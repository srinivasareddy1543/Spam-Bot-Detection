import re
from typing import Dict
from .generic_parser import GenericParser

class TwitterParser:
    """Parser specifically handling Twitter/X profile links."""
    
    @staticmethod
    def is_twitter(input_str: str) -> bool:
        return 'twitter.com' in input_str.lower() or 'x.com' in input_str.lower()
        
    @staticmethod
    def parse(input_str: str) -> Dict:
        # Fallback to generic to get base parsing
        base_result = GenericParser.parse(input_str)
        
        if not base_result.get("success"):
            return base_result
            
        username = base_result.get("username")
        
        # Twitter specific validation (max 15 chars, alphanumeric + underscore)
        if len(username) > 15:
            return {"success": False, "error": "Invalid Twitter/X username: Exceeds 15 characters"}
            
        if not re.match(r'^[a-zA-Z0-9_]+$', username):
            return {"success": False, "error": "Invalid Twitter/X username: Invalid characters"}
            
        return {
            "success": True,
            "platform": "twitter",
            "username": username,
            "normalized_handle": f"@{username}",
            "profile_url": f"https://x.com/{username}",
            "input_type": base_result.get("input_type")
        }
