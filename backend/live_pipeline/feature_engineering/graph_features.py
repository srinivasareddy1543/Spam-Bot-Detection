"""
Graph Feature Generator for Live Profiles.
Computes lightweight graph heuristics WITHOUT full GNN reconstruction.
Matches the 3 graph features used in the training master_feature_matrix.
"""
import numpy as np
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)


def extract_graph_features(profile: Dict[str, Any]) -> Dict[str, float]:
    """
    Derives lightweight graph indicators from profile metadata.
    
    Training used: degree_centrality, betweenness_centrality, clustering_coefficient.
    For live inference, we compute heuristic approximations that correlate
    meaningfully with these graph-computed values.
    """
    followers = max(profile.get('followers_count', 0), 0)
    following = max(profile.get('following_count', 0), 0)
    statuses = max(profile.get('statuses_count', 0), 0)
    engagement_metrics = profile.get('engagement_metrics', {}) or {}
    avg_likes = engagement_metrics.get('avg_likes_per_post', 0)
    avg_retweets = engagement_metrics.get('avg_retweets_per_post', 0)

    total_connections = followers + following

    # --- degree_centrality proxy ---
    # Normalized by typical max observed in training (~200k users)
    # Represents how "connected" this user is in the global network
    degree_centrality = min(total_connections / 100000.0, 1.0)

    # --- betweenness_centrality proxy ---
    # High betweenness = bridges between communities
    # Approximated by retweet-to-follower ratio (bridges get retweeted)
    if followers > 0:
        betweenness_centrality = min((avg_retweets * statuses) / max(followers, 1) * 0.01, 1.0)
    else:
        betweenness_centrality = 0.0

    # --- clustering_coefficient proxy ---
    # High clustering = tight organic community (protective for genuine users)
    # Approximated by engagement density: likes+retweets per post / followers
    if followers > 0 and (avg_likes + avg_retweets) > 0:
        clustering_coefficient = min((avg_likes + avg_retweets) / max(followers * 0.1, 1), 1.0)
    else:
        clustering_coefficient = 0.0

    logger.debug(f"Graph heuristics: degree={degree_centrality:.4f}, "
                 f"betweenness={betweenness_centrality:.4f}, "
                 f"clustering={clustering_coefficient:.4f}")

    return {
        'degree_centrality': float(degree_centrality),
        'betweenness_centrality': float(betweenness_centrality),
        'clustering_coefficient': float(clustering_coefficient),
    }
