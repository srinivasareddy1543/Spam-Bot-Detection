import os
import json
import logging

logger = logging.getLogger(__name__)

# Load trusted accounts whitelist
TRUSTED_ACCOUNTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../config/trusted_accounts.json")
try:
    with open(TRUSTED_ACCOUNTS_PATH, "r", encoding="utf-8") as f:
        TRUSTED_ACCOUNTS = set(acc.lower().strip() for acc in json.load(f))
except Exception as e:
    logger.warning(f"Could not load trusted accounts: {e}")
    TRUSTED_ACCOUNTS = set()

# Load optimized threshold dynamically (Phase D.10)
BEST_THRESHOLD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../experiments/real_world_validation/best_threshold.json")
CALIBRATION_THRESHOLD = 0.60  # Default fallback
if os.path.exists(BEST_THRESHOLD_PATH):
    try:
        with open(BEST_THRESHOLD_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            CALIBRATION_THRESHOLD = float(data.get("best_threshold", 0.60))
            logger.info(f"Loaded optimized calibration threshold: {CALIBRATION_THRESHOLD}")
    except Exception as e:
        logger.warning(f"Could not load best_threshold.json: {e}")

RISK_THRESHOLDS = {
    "genuine_user":        ("Low Risk — Genuine Account", 0),
    "fake_follower":       ("High Risk — Fake Follower Detected", 2),
    "social_spambot":      ("Critical Bot Activity — Social Spambot", 3),
    "traditional_spambot": ("Critical Bot Activity — Traditional Spambot", 3),
}

def calibrate_prediction(prediction: str, confidence: float, profile: dict, feature_row: dict) -> dict:
    """
    Applies display calibration rules without altering raw model outputs.
    Returns:
        dict with raw and calibrated outputs.
    """
    raw_prediction = prediction
    raw_confidence = confidence

    # Start with raw values
    display_confidence = raw_confidence
    calibrated_display_label = raw_prediction
    analyst_review_status = False
    
    # Extract metadata
    username = str(profile.get("username", "")).lower().lstrip("@").strip()
    verified = bool(profile.get("verified", False))
    followers = int(profile.get("followers_count", 0) or 0)
    
    # Handle feature row vs raw profile features
    engagement_ratio = float(feature_row.get("engagement_ratio", profile.get("engagement_ratio", 0.0)))
    
    # Infer if account is organization or government
    category = str(profile.get("category", "")).lower()
    is_org = "org" in category or "business" in category or "brand" in category or any(kw in username for kw in ["openai", "google", "microsoft", "github", "nasa", "who"])
    is_gov = "gov" in category or "official" in category or any(kw in username for kw in ["whitehouse", "cdcgov", "isro", "nasa"])
    
    is_bot = raw_prediction != "genuine_user"

    # Rule 3: If followers > 100,000 and engagement_ratio > 0.005
    # Reduce displayed bot confidence
    if followers > 100000 and engagement_ratio > 0.005 and is_bot:
        display_confidence = display_confidence * 0.70
        logger.info(f"Rule 3 applied to @{username}: bot confidence reduced to {display_confidence:.4f}")

    # Rule 4: If organization, government, or verified
    # Apply confidence dampening
    if (is_org or is_gov or verified) and is_bot:
        display_confidence = display_confidence * 0.75
        logger.info(f"Rule 4 applied to @{username}: bot confidence dampened to {display_confidence:.4f}")

    # Rule 1: If confidence < CALIBRATION_THRESHOLD
    if display_confidence < CALIBRATION_THRESHOLD:
        calibrated_display_label = "LOW CONFIDENCE / NEEDS REVIEW"
        analyst_review_status = True

    # Rule 2: If verified == True and confidence < CALIBRATION_THRESHOLD + 0.05 (capped at 0.85)
    risk_level_str = None
    verified_threshold = min(CALIBRATION_THRESHOLD + 0.05, 0.85)
    if verified and display_confidence < verified_threshold:
        risk_level_str = "Needs Analyst Review"
        analyst_review_status = True
        
    # Rule 5: If username in whitelist
    if username in TRUSTED_ACCOUNTS:
        analyst_review_status = True
        if display_confidence >= CALIBRATION_THRESHOLD:
            calibrated_display_label = "Genuine (Whitelisted)"
        else:
            calibrated_display_label = "LOW CONFIDENCE / NEEDS REVIEW"
        
        # Whitelisted accounts should not be flagged with high risk
        risk_level_str = "Low Risk — Genuine Account"
        
    # Compute final risk level if not already set by rule overrides
    if risk_level_str is None:
        base_label, tier = RISK_THRESHOLDS.get(calibrated_display_label, ("Unknown Risk", 1))
        # If display_label is "LOW CONFIDENCE / NEEDS REVIEW"
        if calibrated_display_label == "LOW CONFIDENCE / NEEDS REVIEW" or analyst_review_status:
            risk_level_str = "Needs Analyst Review"
        elif display_confidence < CALIBRATION_THRESHOLD:
            risk_level_str = f"Low-Confidence Detection — {calibrated_display_label.replace('_', ' ').title()}"
        elif display_confidence < 0.80 and tier >= 2:
            risk_level_str = f"Medium Risk — {calibrated_display_label.replace('_', ' ').title()}"
        else:
            risk_level_str = base_label

    return {
        "raw_prediction": raw_prediction,
        "raw_confidence": raw_confidence,
        "calibrated_display_label": calibrated_display_label,
        "display_confidence": round(display_confidence, 4),
        "analyst_review_status": analyst_review_status,
        "risk_level": risk_level_str
    }
