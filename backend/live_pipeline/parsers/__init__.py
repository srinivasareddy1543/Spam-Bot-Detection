from .twitter_parser import TwitterParser
from .instagram_parser import InstagramParser
from .generic_parser import GenericParser
from typing import Dict

def _looks_like_instagram_username(username: str) -> bool:
    """Heuristic: Instagram allows [a-zA-Z0-9._] up to 30 chars, periods are common.
    Twitter/X only allows [a-zA-Z0-9_], so a '.' in a bare username implies Instagram."""
    clean = username.lstrip('@').strip()
    if 1 <= len(clean) <= 30 and '.' in clean:
        return True
    return False

def parse_social_input(input_str: str) -> Dict:
    """Master parser routing to specific platform logic."""
    if TwitterParser.is_twitter(input_str):
        return TwitterParser.parse(input_str)
    
    if InstagramParser.is_instagram(input_str):
        return InstagramParser.parse(input_str)
        
    # Bare handle fallback — smarter routing based on heuristics
    result = GenericParser.parse(input_str)
    if result.get("success") and result.get("input_type") == "username":
        username_clean = result.get("username", "") or input_str.lstrip('@').strip()
        if _looks_like_instagram_username(username_clean):
            ig_result = InstagramParser.parse(input_str)
            if ig_result.get("success"):
                return ig_result
        tw_result = TwitterParser.parse(input_str)
        if tw_result.get("success"):
            return tw_result
        # Twitter rejected (invalid chars like '.'), try Instagram
        ig_result = InstagramParser.parse(input_str)
        if ig_result.get("success"):
            return ig_result
        return tw_result  # Return original Twitter error if both fail
            
    return result
