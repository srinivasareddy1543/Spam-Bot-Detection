import re
from typing import Dict
from .generic_parser import GenericParser

class InstagramParser:
    """Parser specifically handling Instagram profile links."""
    
    @staticmethod
    def is_instagram(input_str: str) -> bool:
        return 'instagram.com' in input_str.lower()
        
    @staticmethod
    def parse(input_str: str) -> Dict:
        base_result = GenericParser.parse(input_str)
        
        if not base_result.get("success"):
            return base_result
            
        username = base_result.get("username")
        
        # Instagram specific validation (max 30 chars, alphanumeric + underscore + period)
        if len(username) > 30:
            return {"success": False, "error": "Invalid Instagram username: Exceeds 30 characters"}
            
        if not re.match(r'^[a-zA-Z0-9_.]+$', username):
            return {"success": False, "error": "Invalid Instagram username: Invalid characters"}
            
        return {
            "success": True,
            "platform": "instagram",
            "username": username,
            "normalized_handle": f"@{username}",
            "profile_url": f"https://instagram.com/{username}",
            "input_type": base_result.get("input_type")
        }
