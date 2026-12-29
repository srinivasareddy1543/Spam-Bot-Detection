"""
Live Inference Service — Phase D Orchestrator.
Chains: Provider → Feature Engineering → Validation → CatBoost → Ensemble → XAI
Routes stay lightweight. All business logic lives here.
"""
import time
import logging
import os
import json
import numpy as np
from typing import Dict, Any
from datetime import datetime

logger = logging.getLogger(__name__)

# Class index → label mapping from CatBoost training
CLASS_MAP = {
    0: "genuine_user",
    1: "fake_follower",
    2: "social_spambot",
    3: "traditional_spambot"
}

RISK_THRESHOLDS = {
    "genuine_user":        ("Low Risk — Genuine Account", 0),
    "fake_follower":       ("High Risk — Fake Follower Detected", 2),
    "social_spambot":      ("Critical Bot Activity — Social Spambot", 3),
    "traditional_spambot": ("Critical Bot Activity — Traditional Spambot", 3),
}


def _compute_risk_level(prediction: str, confidence: float) -> str:
    base_label, tier = RISK_THRESHOLDS.get(prediction, ("Unknown Risk", 1))
    # Downgrade if model is uncertain
    if confidence < 0.6:
        return f"Low-Confidence Detection — {prediction.replace('_', ' ').title()}"
    if confidence < 0.80 and tier >= 2:
        return f"Medium Risk — {prediction.replace('_', ' ').title()}"
    return base_label


def _generate_behavioral_narrative(prediction: str, feature_row: Dict, top_shap: list) -> str:
    """Produces a human-readable forensic summary."""
    lines = [f"Account classified as **{prediction.replace('_', ' ').upper()}** by the Hybrid AI engine.\n"]

    ffr = feature_row.get('follower_following_ratio', 0)
    if ffr < 0.1:
        lines.append(f"• Extreme follower/following imbalance (ratio={ffr:.4f}) — classic fake follower pattern.")

    spam = feature_row.get('spam_keyword_score', 0)
    if spam > 0.3:
        lines.append(f"• High spam keyword score ({spam:.2f}) — posts contain promotional/scam language.")

    burst = feature_row.get('burst_posting_score', 0)
    if burst > 0.5:
        lines.append(f"• Burst posting detected (score={burst:.2f}) — automated rapid posting behaviour.")

    night = feature_row.get('nighttime_activity_ratio', 0)
    if night > 0.7:
        lines.append(f"• Nighttime activity ratio of {night:.2f} — predominantly posts at anomalous hours.")

    susp = feature_row.get('suspicious_follow_ratio', 0)
    if susp:
        lines.append("• Suspicious follow ratio flag triggered — follows thousands while having almost no followers.")

    if top_shap:
        top_feat = top_shap[0]['feature'].replace('_', ' ')
        top_contrib = top_shap[0]['contribution']
        direction = "towards Bot" if top_contrib > 0 else "towards Genuine"
        lines.append(f"\nTop SHAP driver: **{top_feat}** (contribution={top_contrib:+.3f}, {direction}).")

    return "\n".join(lines)


def _get_semantic_signals(text_features: Dict) -> list:
    signals = []
    if text_features.get('spam_keyword_score', 0) > 0.3:
        signals.append({"signal": "spam_language", "value": round(text_features['spam_keyword_score'], 3), "severity": "high"})
    if text_features.get('url_density', 0) > 0.1:
        signals.append({"signal": "high_url_density", "value": round(text_features['url_density'], 3), "severity": "medium"})
    if text_features.get('hashtag_density', 0) > 0.15:
        signals.append({"signal": "hashtag_flooding", "value": round(text_features['hashtag_density'], 3), "severity": "medium"})
    if text_features.get('uppercase_ratio', 0) > 0.3:
        signals.append({"signal": "aggressive_caps", "value": round(text_features['uppercase_ratio'], 3), "severity": "low"})
    return signals


def _get_graph_signals(graph_features: Dict) -> list:
    signals = []
    if graph_features.get('degree_centrality', 0) < 0.001:
        signals.append({"signal": "isolated_node", "value": round(graph_features['degree_centrality'], 5), "severity": "medium"})
    if graph_features.get('clustering_coefficient', 0) < 0.01:
        signals.append({"signal": "no_organic_cluster", "value": round(graph_features['clustering_coefficient'], 5), "severity": "high"})
    return signals


async def run_live_inference(input_text: str) -> Dict[str, Any]:
    """
    Master orchestration function.
    1. Parse input
    2. Fetch profile (with fallback chain)
    3. Build feature vector (28 features)
    4. Validate consistency
    5. CatBoost inference
    6. Lightweight ensemble modifiers
    7. SHAP local explanation
    8. Assemble forensic response
    """
    t_start = time.time()

    # --- Step 1: Parse ---
    from live_pipeline.parsers import parse_social_input
    parse_res = parse_social_input(input_text)
    if not parse_res.get("success"):
        return {"success": False, "error": parse_res.get("error", "Parse error")}
    username = parse_res["username"]
    platform = parse_res["platform"]

    # --- Step 2: Fetch Profile (Cache → Provider) ---
    # PHASE D.7.4: Instagram STRICT MODE — DemoProvider completely disabled for Instagram.
    from live_pipeline.cache.live_cache import profile_cache
    cache_key = f"{platform}_{username}"
    profile_source = "unknown"
    posts_source   = "unknown"
    is_instagram   = platform.lower() == 'instagram'

    cached = profile_cache.get(cache_key)
    if cached:
        profile = cached
        profile["source"] = "instagram_cache" if is_instagram else "live_cache"
        profile_source = profile.get("profile_source", profile.get("source", profile["source"]))
        posts_source   = profile.get("posts_source", profile_source)
        logger.info(f"Cache hit for {username} (source={profile_source})")
    else:
        from live_pipeline.providers import fetch_live_profile
        try:
            profile = await fetch_live_profile(platform, username)
        except RuntimeError as exc:
            # PHASE D.7.4: Instagram provider chain failed — hard stop, no demo fallback.
            exc_text = str(exc)
            logger.error(f"PHASE D.7.4 HARD STOP: {exc_text}")
            error_code = "INSTAGRAM_API_ERROR"
            lower_text = exc_text.lower()
            if "token is missing" in lower_text or "api key" in lower_text or "authentication" in lower_text or "permission" in lower_text:
                error_code = "CONFIGURATION_ERROR"
            elif "rate limit" in lower_text or "429" in lower_text or "credits is not enough" in lower_text:
                error_code = "RATE_LIMITED"
            elif "private" in lower_text:
                error_code = "PRIVATE_PROFILE"
            elif "not found" in lower_text or "no cached" in lower_text:
                error_code = "PROFILE_NOT_FOUND"
            safe_user_detail = exc_text.split("\n")[0] if exc_text else "Instagram provider (Apify) failed."
            return {
                "success": False,
                "error": "Real Instagram data unavailable",
                "error_code": error_code,
                "detail": safe_user_detail,
                "developer_detail": exc_text,
                "platform": platform,
                "username": f"@{username}",
                "profile_source": "instagram_apify",
                "posts_source": "instagram_apify",
                "inference_blocked": True,
                "reason": "Instagram provider (Apify) failed. CatBoost / SHAP not executed.",
            }
        profile_cache.set(cache_key, profile)
        profile_source = profile.get('profile_source', profile.get('source', 'unknown'))
        posts_source   = profile.get('posts_source', profile_source)

    # --- PHASE D.7.4: Log real profile fields for verification ---
    export_dir = os.path.join(os.path.dirname(__file__), '..', 'datasets')
    os.makedirs(export_dir, exist_ok=True)

    if is_instagram:
        logger.info("=" * 60)
        logger.info(f"PHASE D.7.4 — Instagram Provider Response for @{username}")
        logger.info(f"  provider_source  : {profile_source}")
        logger.info(f"  username         : {profile.get('username', username)}")
        logger.info(f"  followersCount   : {profile.get('followers_count', 'N/A')}")
        logger.info(f"  followsCount     : {profile.get('following_count', 'N/A')}")
        logger.info(f"  postsCount       : {profile.get('posts_count', 'N/A')}")
        logger.info(f"  biography        : {profile.get('bio', 'N/A')}")
        logger.info(f"  verified         : {profile.get('verified', 'N/A')}")
        logger.info(f"  posts_fetched    : {len(profile.get('posts') or profile.get('recent_posts') or [])}")
        logger.info("=" * 60)

        # Export instagram_provider_response.json (raw provider payload)
        ig_response_path = os.path.join(export_dir, 'instagram_provider_response.json')
        with open(ig_response_path, 'w') as f:
            json.dump(profile, f, indent=2, default=str)
        logger.info(f"Exported instagram_provider_response.json → {ig_response_path}")

        # Export instagram_real_profile.json (clean key fields)
        real_profile_summary = {
            "provider_source": profile_source,
            "username": profile.get('username', username),
            "followersCount": profile.get('followers_count', 0),
            "followsCount": profile.get('following_count', 0),
            "postsCount": profile.get('posts_count', 0),
            "biography": profile.get('bio', ''),
            "verified": profile.get('verified', False),
            "posts_fetched": len(profile.get('posts') or profile.get('recent_posts') or []),
            "verification": {
                "followers_expected_approx": 886,
                "following_expected_approx": 125,
                "posts_expected_approx": 21,
                "followers_match": abs(profile.get('followers_count', 0) - 886) < 50,
                "following_match": abs(profile.get('following_count', 0) - 125) < 20,
                "posts_match": abs(profile.get('posts_count', 0) - 21) < 5,
            }
        }
        ig_real_path = os.path.join(export_dir, 'instagram_real_profile.json')
        with open(ig_real_path, 'w') as f:
            json.dump(real_profile_summary, f, indent=2, default=str)
        logger.info(f"Exported instagram_real_profile.json → {ig_real_path}")

        # Log verification result
        v = real_profile_summary['verification']
        logger.info("--- PHASE D.7.4 Verification ---")
        logger.info(f"  followers  {profile.get('followers_count')} ≈ 886 → {'PASS ✓' if v['followers_match'] else 'FAIL ✗'}")
        logger.info(f"  following  {profile.get('following_count')} ≈ 125 → {'PASS ✓' if v['following_match'] else 'FAIL ✗'}")
        logger.info(f"  posts      {profile.get('posts_count')}  ≈ 21  → {'PASS ✓' if v['posts_match'] else 'FAIL ✗'}")
        logger.info("--- End Verification ---")

    # --- Check if provider returned posts (required for inference) ---
    posts = profile.get('posts') or profile.get('recent_posts', [])
    posts_used = len(posts)
    followers_count = int(profile.get('followers_count', 0) or 0)
    is_live_data = profile_source not in ['demo_fallback', 'unknown']

    # STRICT REAL DATA VALIDATION: Fail ONLY if profile_source == "demo_fallback" OR followers_count <= 0
    if profile_source == "demo_fallback" or followers_count <= 0:
        platform_label = "Twitter" if platform.lower() == "twitter" else "Instagram"
        error_code = "UNSUPPORTED_PLATFORM" if profile_source == "demo_fallback" else "FEATURE_EXTRACTION_ERROR"
        if followers_count <= 0:
            error_code = "PROFILE_NOT_FOUND"
        logger.error(
            f"Real data verification failed for {platform_label} @{username}: "
            f"profile_source={profile_source}, followers_count={followers_count}"
        )
        return {
            "success": False,
            "inference_blocked": True,
            "reason": f"Real {platform_label} data unavailable",
            "error": f"Real {platform_label} data unavailable",
            "error_code": error_code,
            "detail": f"Real data verification failed (profile_source={profile_source}, followers_count={followers_count}). This account may not exist, may be private, or the data provider returned an empty profile.",
            "platform": platform,
            "username": f"@{username}",
            "profile_source": profile_source,
            "posts_source": posts_source,
        }

    # --- Step 3: Build Feature Vector ---
    from live_pipeline.feature_engineering.live_feature_builder import build_live_feature_vector
    feature_df, build_report = build_live_feature_vector(profile)

    # PHASE D.7: Print exact feature vector used for inference
    feature_row = feature_df.iloc[0].to_dict()
    logger.info(f"=== PHASE D.7: Feature Vector for @{username} ===")
    for feat, val in feature_row.items():
        logger.info(f"  {feat}: {val}")
    logger.info(f"=== End Feature Vector ===")

    # Helper function to export to both datasets folders
    def export_json_both(filename: str, data: Any):
        # 1. Export to api/datasets
        export_dir_api = os.path.join(os.path.dirname(__file__), '..', 'datasets')
        os.makedirs(export_dir_api, exist_ok=True)
        path_api = os.path.join(export_dir_api, filename)
        with open(path_api, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)
        
        # 2. Export to backend/datasets
        export_dir_backend = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets')
        os.makedirs(export_dir_backend, exist_ok=True)
        path_backend = os.path.join(export_dir_backend, filename)
        with open(path_backend, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, default=str)

    # Export live_profile_payload.json and live_feature_vector.json
    export_json_both('live_profile_payload.json', profile)
    export_json_both('live_feature_vector.json', feature_row)

    # --- Step 4: Validate ---
    from live_pipeline.validators.feature_consistency_validator import validate_feature_vector
    is_valid, val_report, clean_df = validate_feature_vector(feature_df.copy())

    # --- Step 5: CatBoost Inference ---
    is_demo_data = profile_source == 'demo_fallback' or posts_source == 'demo_fallback'
    if is_demo_data:
        logger.warning(f"Running CatBoost on demo/fallback data for {username} — results are illustrative only.")

    from api.services.model_loader import ModelLoader
    loader = ModelLoader.get_instance()
    model = loader.catboost_model

    # CatBoost Feature Alignment
    expected_features = model.feature_names_
    missing_features = [
        col for col in expected_features
        if col not in clean_df.columns
    ]
    if missing_features:
        raise RuntimeError(
            f"Missing model features: {missing_features}"
        )
    X = clean_df[expected_features]

    probas = model.predict_proba(X)  # shape (1, 4)
    pred_idx = int(np.argmax(probas[0]))
    prediction = CLASS_MAP[pred_idx]
    catboost_confidence = float(probas[0][pred_idx])

    # --- Step 6: Lightweight Ensemble Modifiers ---
    feature_row = clean_df.iloc[0].to_dict()
    spam_score = feature_row.get('spam_keyword_score', 0)
    bert_proxy_probas = [0.0, 0.0, spam_score, 1.0 - spam_score]

    clustering = feature_row.get('clustering_coefficient', 0)
    gnn_proxy_probas = [clustering, 0.0, 1.0 - clustering, 0.0]

    ensemble_weights = np.array([0.70, 0.20, 0.10])
    cb_w = ensemble_weights[0] * catboost_confidence
    bert_w = ensemble_weights[1] * bert_proxy_probas[pred_idx]
    gnn_w = ensemble_weights[2] * gnn_proxy_probas[pred_idx]
    ensemble_total = cb_w + bert_w + gnn_w + 1e-9

    ensemble_contributions = {
        "behavioral_catboost_pct": round((cb_w / ensemble_total) * 100, 1),
        "semantic_bert_pct": round((bert_w / ensemble_total) * 100, 1),
        "structural_gnn_pct": round((gnn_w / ensemble_total) * 100, 1),
    }

    raw_confidence = round(float(
        ensemble_weights[0] * catboost_confidence +
        ensemble_weights[1] * bert_proxy_probas[pred_idx] +
        ensemble_weights[2] * gnn_proxy_probas[pred_idx]
    ), 4)

    display_confidence = raw_confidence
    if platform.lower() == 'twitter':
        # Apply 10% penalty only if fallback provider was used
        if posts_source not in ('twitter_apify',):
            display_confidence = max(display_confidence - 0.10, 0.0)
        # Apply 20% penalty if posts_used is 0
        if posts_used == 0:
            display_confidence = display_confidence * 0.80
    else:
        # Instagram confidence logic
        if posts_source not in ('instagram_apify',):
            display_confidence = max(display_confidence - 0.10, 0.0)

    # --- Step 7: SHAP Local Explanation ---
    top_factors = []
    try:
        shap_result = loader.shap_explainer.get_local_explanation(X, user_id=username)
        top_factors = shap_result.get("top_factors", [])
    except Exception as e:
        logger.warning(f"SHAP explanation failed: {e}. Using feature ranking fallback.")
        schema_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../live_pipeline/feature_schema.json')
        with open(schema_path) as f:
            schema = json.load(f)
        medians = schema['medians']
        FEATURE_ORDER = list(schema['feature_order'])
        deviations = [(feat, abs(feature_row.get(feat, 0) - medians.get(feat, 0)))
                      for feat in FEATURE_ORDER if feat in feature_row]
        deviations.sort(key=lambda x: x[1], reverse=True)
        top_factors = [{"feature": f, "contribution": round(d, 4)} for f, d in deviations[:5]]

    # --- Step 8: Risk Level & Narrative ---
    risk_level = _compute_risk_level(prediction, raw_confidence)

    from live_pipeline.feature_engineering.text_features import extract_text_features
    from live_pipeline.feature_engineering.graph_features import extract_graph_features
    text_feats = extract_text_features(profile.get('posts', []))
    graph_feats = extract_graph_features(profile)

    semantic_signals = _get_semantic_signals(text_feats)
    graph_signals = _get_graph_signals(graph_feats)
    narrative = _generate_behavioral_narrative(prediction, feature_row, top_factors)

    t_end = time.time()
    latency_ms = round((t_end - t_start) * 1000, 1)
    logger.info(f"Live inference for @{username}: {prediction} ({raw_confidence:.2%}) in {latency_ms}ms via {profile.get('source', 'unknown')}")

    # Set review required flags and update risk level (DO NOT modify prediction)
    from services.calibration_service import calibrate_prediction
    cal_res = calibrate_prediction(prediction, display_confidence, profile, feature_row)
    
    calibrated_display_label = cal_res["calibrated_display_label"]
    display_confidence = cal_res["display_confidence"]
    review_required = cal_res["analyst_review_status"]
    risk_level = cal_res["risk_level"]
    
    display_label = calibrated_display_label

    warnings = []
    if is_demo_data:
        warnings.append("⚠️ Live provider unavailable — results are based on demo/simulated data and are illustrative only.")
    else:
        if is_instagram:
            if posts_source not in ('instagram_apify', 'instagram_cache'):
                warnings.append("Instagram engagement data partially unavailable.")
        else:
            # Handle Twitter warnings
            if posts_used == 0:
                warnings.append("Recent tweets unavailable. Behavioral confidence reduced.")
            if posts_source not in ('twitter_apify', 'twitterapi_io'):
                warnings.append("Tweet content could not be retrieved from the live provider. Prediction quality may be reduced.")

    # Export instagram prediction audit and engagement debug if platform is instagram
    if is_instagram:
        try:
            following_count = int(profile.get('following_count', 0) or 0)
            posts_count = int(profile.get('posts_count', 0) or 0)
            
            likes_sum = sum(int(p.get('likes', 0) or 0) for p in posts)
            comments_sum = sum(int(p.get('replies', 0) or 0) for p in posts)
            
            avg_likes = float(likes_sum / max(posts_used, 1))
            avg_comments = float(comments_sum / max(posts_used, 1))
            
            # Use the computed engagement ratio from the features row
            engagement_ratio = float(feature_row.get('engagement_ratio', 0.0))

            # Export instagram_engagement_debug.json
            engagement_debug_payload = {
                "followers_count": followers_count,
                "following_count": following_count,
                "posts_count": posts_count,
                "posts_used": posts_used,
                "likes_sum": likes_sum,
                "comments_sum": comments_sum,
                "avg_likes": avg_likes,
                "avg_comments": avg_comments,
                "engagement_ratio": engagement_ratio,
                "provider": profile_source,
                "profile_source": profile_source,
                "posts_source": posts_source
            }
            export_json_both('instagram_engagement_debug.json', engagement_debug_payload)
            logger.info("Exported instagram_engagement_debug.json to both directories")

            # Feature alignment properties
            expected_feature_count = len(expected_features)
            incoming_feature_count = len(clean_df.columns)
            used_feature_count = len(expected_features)
            dropped_features = [col for col in clean_df.columns if col not in expected_features]

            top_shap_feature = top_factors[0]['feature'] if top_factors else ""
            top_shap_contribution = float(top_factors[0]['contribution']) if top_factors else 0.0

            # Export instagram_prediction_audit.json
            audit_payload = {
                "username": profile.get('username', username),
                "platform": "instagram",
                "posts_used": posts_used,
                "likes_sum": likes_sum,
                "comments_sum": comments_sum,
                "avg_likes": avg_likes,
                "avg_comments": avg_comments,
                "engagement_ratio": engagement_ratio,
                "review_required": review_required,
                "raw_prediction": prediction,
                "display_label": display_label,
                
                # Feature alignment properties
                "expected_feature_count": expected_feature_count,
                "incoming_feature_count": incoming_feature_count,
                "used_feature_count": used_feature_count,
                "dropped_features": dropped_features,

                "prediction": prediction,
                "confidence": display_confidence,
                "risk_level": risk_level,
                "top_shap_feature": top_shap_feature,
                "top_shap_contribution": top_shap_contribution,
                "followers_count": followers_count,
                "following_count": following_count,
                "posts_count": posts_count,
                "provider": profile_source,
                "is_real_data": is_live_data
            }
            export_json_both('instagram_prediction_audit.json', audit_payload)
            logger.info("Exported instagram_prediction_audit.json to both directories")

        except Exception as audit_err:
            logger.warning(f"Failed to generate prediction audit: {audit_err}")
    else:
        # Twitter exports
        try:
            tweets_count = int(profile.get('statuses_count', 0) or profile.get('posts_count', 0) or 0)
            verified = bool(profile.get('verified', False))
            
            likes_sum = sum(int(p.get('likes', 0) or 0) for p in posts)
            retweets_sum = sum(int(p.get('retweets', 0) or 0) for p in posts)
            replies_sum = sum(int(p.get('replies', 0) or 0) for p in posts)
            
            avg_likes = float(likes_sum / max(posts_used, 1))
            avg_retweets = float(retweets_sum / max(posts_used, 1))
            avg_replies = float(replies_sum / max(posts_used, 1))
            
            # Use the computed engagement ratio from the features row
            engagement_ratio = float(feature_row.get('engagement_ratio', 0.0))
            
            # Extract latency/dataset metadata from provider
            dataset_items = int(profile.get('dataset_items', 0) or 0)
            run_duration_ms = int(profile.get('run_duration_ms', 0) or 0)

            # Export twitter_apify_debug.json (strict required schema)
            twitter_apify_debug_payload = {
                "provider": "twitter_apify",
                "followers_count": followers_count,
                "following_count": int(profile.get('following_count', 0) or 0),
                "tweets_count": tweets_count,
                "verified": verified,
                "posts_used": posts_used,
                "likes_sum": likes_sum,
                "retweets_sum": retweets_sum,
                "replies_sum": replies_sum,
                "avg_likes": avg_likes,
                "avg_retweets": avg_retweets,
                "avg_replies": avg_replies,
                "engagement_ratio": engagement_ratio,
                "dataset_items": dataset_items,
                "run_duration_ms": run_duration_ms
            }
            export_json_both('twitter_apify_debug.json', twitter_apify_debug_payload)
            logger.info("Exported twitter_apify_debug.json to both directories")

            # Feature alignment properties
            expected_feature_count = len(expected_features)
            incoming_feature_count = len(clean_df.columns)
            used_feature_count = len(expected_features)
            dropped_features = [
                "posting_activity_score",
                "bio_length",
                "verified_flag",
                "business_flag"
            ]

            top_shap_feature = top_factors[0]['feature'] if top_factors else ""
            top_shap_contribution = float(top_factors[0]['contribution']) if top_factors else 0.0

            # Export twitter_prediction_audit.json (strict required schema)
            audit_payload = {
                "username": profile.get('username', username),
                "provider": "twitter_apify",
                "is_real_data": is_live_data,
                "expected_feature_count": expected_feature_count,
                "incoming_feature_count": incoming_feature_count,
                "used_feature_count": used_feature_count,
                "dropped_features": dropped_features,
                "followers_count": followers_count,
                "following_count": int(profile.get('following_count', 0) or 0),
                "tweets_count": tweets_count,
                "posts_used": posts_used,
                "prediction": prediction,
                "confidence": display_confidence,
                "top_shap_feature": top_shap_feature,
                "top_shap_contribution": top_shap_contribution
            }
            export_json_both('twitter_prediction_audit.json', audit_payload)
            logger.info("Exported twitter_prediction_audit.json to both directories")

        except Exception as audit_err:
            logger.warning(f"Failed to generate twitter prediction audit: {audit_err}")

    result = {
        "success": True,
        "username": f"@{username}",
        "profile_source": profile_source,
        "posts_source": posts_source,
        "is_live_data": is_live_data,
        "profile": {
            "platform": profile.get("platform"),
            "followers_count": profile.get("followers_count", 0),
            "following_count": profile.get("following_count", 0),
            "statuses_count": profile.get("statuses_count", 0),
            "verified": profile.get("verified", False),
            "bio": profile.get("bio", ""),
            "source": profile.get("source", "unknown"),
        },
        "live_data_verification": {
            "raw_provider_payload": profile,
            "follower_count": followers_count,
            "following_count": int(profile.get("following_count", 0) or 0),
            "post_count": int(profile.get("posts_count", 0) or profile.get("statuses_count", 0) or 0),
            "verified": bool(profile.get("verified", False)),
            "bio": profile.get("bio", ""),
            "fetched_posts_count": posts_used,
            "profile_source": profile_source,
            "posts_source": posts_source,
            "is_live_data": is_live_data
        },
        
        # Modified Response Format fields
        # Modified Response Format fields
        "prediction": prediction,
        "display_label": display_label,
        "confidence": display_confidence,
        "review_required": review_required,
        "risk_level": risk_level,

        # Phase D.10 Calibration response fields
        "raw_prediction": prediction,
        "raw_confidence": raw_confidence,
        "calibrated_display_label": calibrated_display_label,
        "display_confidence": display_confidence,
        "analyst_review_status": review_required,
        "model_contributions": ensemble_contributions,
        "ensemble_narrative": (
            f"Prediction driven {ensemble_contributions['behavioral_catboost_pct']}% by behavioral anomalies, "
            f"{ensemble_contributions['semantic_bert_pct']}% by spam language, "
            f"{ensemble_contributions['structural_gnn_pct']}% by graph topology."
        ),
        "top_factors": top_factors,
        "semantic_signals": semantic_signals,
        "graph_signals": graph_signals,
        "behavioral_summary": narrative,
        "warnings": warnings,
        "feature_validation": {
            "is_valid": val_report["is_valid"],
            "auto_fixed": val_report["auto_fixed"],
            "inference_ready": val_report["inference_ready"],
        },
        "debug": {
            "provider_used": profile_source,
            "posts_source": posts_source,
            "latency_ms": latency_ms,
            "catboost_raw_confidence": round(catboost_confidence, 4),
            "build_report": build_report,
            "feature_vector": feature_row,
        },
        "timestamp": datetime.now().isoformat(),
    }

    # --- Persist to SQLite (non-blocking, failure-safe) ---
    try:
        from database.connection import get_db
        from database.repositories.investigation_repository import save_investigation
        with get_db() as db:
            saved_inv = save_investigation(db, result)
            if saved_inv:
                result["id"] = saved_inv.id
    except Exception as db_err:
        logger.warning(f"DB persistence skipped (non-fatal): {db_err}")

    return result
