import re
from typing import Dict, Optional

class GenericParser:
    """Base class and fallback parser for generic social profiles."""
    
    @staticmethod
    def parse(input_str: str) -> Dict:
        """Parses a generic social input string."""
        input_str = input_str.strip()
        
        if not input_str:
            return {"success": False, "error": "Input cannot be empty"}
            
        # Detect if it's a URL
        is_url = input_str.startswith('http://') or input_str.startswith('https://') or 'www.' in input_str
        
        # Strip protocol and www if present
        cleaned = re.sub(r'^https?://', '', input_str)
        cleaned = re.sub(r'^www\.', '', cleaned)
        
        # Check invalid characters (basic safety)
        if re.search(r'[<>{}[\];\'"\\]', cleaned):
            return {"success": False, "error": "Invalid characters detected"}
            
        if is_url:
            parts = [p for p in cleaned.split('/') if p]
            if len(parts) >= 2:
                domain = parts[0]
                username = parts[1].split('?')[0] # strip queries
                return {
                    "success": True,
                    "platform": "unknown",
                    "domain": domain,
                    "username": username,
                    "normalized_handle": f"@{username}",
                    "profile_url": f"https://{domain}/{username}",
                    "input_type": "url"
                }
            else:
                return {"success": False, "error": "Malformed profile URL"}
                
        # If it's just a username
        username = input_str.lstrip('@')
        if not re.match(r'^[a-zA-Z0-9_.]+$', username):
            return {"success": False, "error": "Invalid username format"}
            
        return {
            "success": True,
            "platform": "unknown",
            "username": username,
            "normalized_handle": f"@{username}",
            "profile_url": f"https://unknown.com/{username}",
            "input_type": "username"
        }
