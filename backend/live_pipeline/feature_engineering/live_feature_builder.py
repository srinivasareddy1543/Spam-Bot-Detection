"""
Live Feature Builder — Master Orchestrator.
Assembles all feature modules and outputs an inference-ready DataFrame
matching the exact training schema (28 features, same order, same dtypes).
"""
import os
import json
import numpy as np
import pandas as pd
import logging
from typing import Dict, Any, Tuple
from datetime import datetime

from .behavioral_features import extract_behavioral_features
from .temporal_features import extract_temporal_features
from .text_features import extract_text_features
from .graph_features import extract_graph_features

logger = logging.getLogger(__name__)

# Load schema once at module level
_SCHEMA_PATH = os.path.join(os.path.dirname(__file__), '..', 'feature_schema.json')

def _load_schema() -> Dict:
    with open(_SCHEMA_PATH, 'r') as f:
        return json.load(f)

SCHEMA = _load_schema()
FEATURE_ORDER = SCHEMA['feature_order']
MEDIANS = SCHEMA['medians']


def build_live_feature_vector(profile: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict]:
    """
    Main entry point. Converts a raw provider profile dict into an
    inference-ready DataFrame matching the 28-feature training schema.
    
    Returns:
        (feature_df, validation_report)
    """
    username = profile.get('username', 'unknown')
    posts = profile.get('posts') or profile.get('recent_posts', [])
    
    logger.info(f"Building live feature vector for @{username} ({len(posts)} posts)")
    
    # --- Compute account_age_days from profile timestamps if not pre-computed ---
    if 'account_age_days' not in profile or not profile.get('account_age_days'):
        created_at = profile.get('account_created_at', '')
        if created_at:
            try:
                created_at = created_at.replace('Z', '+00:00')
                created_dt = datetime.fromisoformat(created_at)
                now_dt = datetime.now(created_dt.tzinfo)
                profile['account_age_days'] = max((now_dt - created_dt).days, 1)
            except Exception:
                profile['account_age_days'] = MEDIANS.get('account_age_days', 2725)
        else:
            profile['account_age_days'] = MEDIANS.get('account_age_days', 2725)

    # --- Extract from each module ---
    behavioral = extract_behavioral_features(profile)
    temporal = extract_temporal_features(posts)
    text = extract_text_features(posts)
    graph = extract_graph_features(profile)

    # --- Merge all features into one flat dict ---
    all_features = {**behavioral, **temporal, **text, **graph}

    # --- Build validation report ---
    matched = []
    fallback = []
    missing = []

    row = {}
    for feat in FEATURE_ORDER:
        if feat in all_features and all_features[feat] is not None:
            val = all_features[feat]
            # Replace NaN / Inf safely
            if np.isnan(val) or np.isinf(val):
                fallback_val = MEDIANS.get(feat, 0.0)
                logger.warning(f"NaN/Inf in {feat}, replacing with median {fallback_val}")
                row[feat] = fallback_val
                fallback.append(feat)
            else:
                row[feat] = val
                matched.append(feat)
        else:
            fallback_val = MEDIANS.get(feat, 0.0)
            logger.warning(f"Missing feature: {feat}, using median fallback {fallback_val}")
            row[feat] = fallback_val
            fallback.append(feat)
            missing.append(feat)

    # --- Construct DataFrame with exact column order ---
    df = pd.DataFrame([row], columns=FEATURE_ORDER)

    # --- Apply log1p transform to skewed features ---
    log_transform_cols = [
        'follower_following_ratio', 'account_age_days', 'tweets_per_day',
        'favorites_per_day', 'posting_interval_mean', 'posting_interval_std'
    ]
    for col in log_transform_cols:
        if col in df.columns:
            df[col] = np.log1p(df[col].clip(lower=0))

    validation_report = {
        'username': username,
        'timestamp': datetime.now().isoformat(),
        'total_features': len(FEATURE_ORDER),
        'matched_features': len(matched),
        'fallback_features': len(fallback),
        'missing_fields': missing,
        'matched_list': matched,
        'fallback_list': fallback,
        'post_count_used': len(posts),
        'normalization_applied': log_transform_cols,
        'status': 'ready' if len(missing) == 0 else 'partial_fallback',
    }

    logger.info(f"Feature vector built: {len(matched)} matched, {len(fallback)} fallbacks, {len(missing)} missing")
    return df, validation_report
