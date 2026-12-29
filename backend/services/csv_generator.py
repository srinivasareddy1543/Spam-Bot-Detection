"""
CSV Generator — structured flat export for a single investigation report.
"""
import os
import csv
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

CSV_FIELDS = [
    "investigation_id",
    "platform",
    "username",
    "prediction",
    "display_label",
    "confidence",
    "risk_level",
    "followers_count",
    "following_count",
    "posts_count",
    "verified",
    "profile_source",
    "posts_source",
    "is_live_data",
]

def generate_csv(report_data: Dict[str, Any], output_path: str) -> str:
    """
    Generates a structured flat CSV file from formatted report data.
    Returns the path to the saved file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    ldv = report_data.get("live_data_verification") or {}
    profile = report_data.get("profile") or {}
    
    row = {
        "investigation_id": report_data.get("investigation_id", ""),
        "platform":         report_data.get("platform", "").lower(),
        "username":         report_data.get("username", ""),
        "prediction":       report_data.get("prediction", ""),
        "display_label":   report_data.get("display_label", ""),
        "confidence":       report_data.get("confidence", 0.0),
        "risk_level":       report_data.get("risk_level", ""),
        "followers_count":   profile.get("followers", 0),
        "following_count":   profile.get("following", 0),
        "posts_count":       profile.get("statuses", 0),
        "verified":         "True" if ldv.get("verified") else "False",
        "profile_source":    report_data.get("profile_source", "unknown"),
        "posts_source":      report_data.get("posts_source", "unknown"),
        "is_live_data":      "True" if report_data.get("is_live_data", True) else "False",
    }
    
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerow(row)
        
    logger.info(f"CSV compiled successfully: {output_path}")
    return output_path
