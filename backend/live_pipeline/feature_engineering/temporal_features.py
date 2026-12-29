"""
Temporal Feature Generator for Live Profiles.
Derives temporal posting patterns from available post timestamps.
"""
import numpy as np
import logging
from typing import Dict, Any, List
from datetime import datetime

logger = logging.getLogger(__name__)


def extract_temporal_features(posts: List[Dict[str, Any]]) -> Dict[str, float]:
    """Derives temporal features from a list of posts with timestamps."""
    
    # Default neutral values if no posts
    defaults = {
        'posting_interval_mean': 0.0,
        'posting_interval_std': 0.0,
        'nighttime_activity_ratio': 0.0,
        'burst_posting_score': 0.0,
        'activity_regularization_score': 0.0,
    }
    
    if not posts or len(posts) < 2:
        logger.debug("Not enough posts for temporal analysis. Using defaults.")
        return defaults

    timestamps = []
    for p in posts:
        created = p.get('created_at')
        if created:
            try:
                if isinstance(created, str):
                    # Handle ISO format
                    created = created.replace('Z', '+00:00')
                    ts = datetime.fromisoformat(created)
                    timestamps.append(ts)
            except Exception:
                continue

    if len(timestamps) < 2:
        return defaults

    timestamps_sorted = sorted(timestamps)

    # Posting intervals in hours
    intervals = []
    for i in range(1, len(timestamps_sorted)):
        delta = (timestamps_sorted[i] - timestamps_sorted[i-1]).total_seconds() / 3600.0
        intervals.append(abs(delta))

    posting_interval_mean = float(np.mean(intervals)) if intervals else 0.0
    posting_interval_std = float(np.std(intervals)) if intervals else 0.0

    # Nighttime activity ratio (10PM - 6AM local proxy using UTC)
    nighttime_count = sum(1 for t in timestamps_sorted if t.hour >= 22 or t.hour <= 6)
    nighttime_activity_ratio = nighttime_count / len(timestamps_sorted)

    # Burst posting: posts within 10 minutes of each other
    burst_count = sum(1 for iv in intervals if iv < 0.167)  # 10 mins = 0.167 hrs
    burst_posting_score = burst_count / max(len(intervals), 1)

    # Activity regularization: inverse of coefficient of variation (predictability)
    if posting_interval_mean > 0:
        cv = posting_interval_std / posting_interval_mean
        activity_regularization_score = 1.0 / (1.0 + cv)
    else:
        activity_regularization_score = 0.0

    logger.debug(f"Temporal features: interval_mean={posting_interval_mean:.2f}h, "
                 f"night_ratio={nighttime_activity_ratio:.3f}, burst={burst_posting_score:.3f}")

    return {
        'posting_interval_mean': float(posting_interval_mean),
        'posting_interval_std': float(posting_interval_std),
        'nighttime_activity_ratio': float(nighttime_activity_ratio),
        'burst_posting_score': float(burst_posting_score),
        'activity_regularization_score': float(activity_regularization_score),
    }
