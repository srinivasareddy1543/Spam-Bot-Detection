"""
Report Formatter — normalizes a raw investigation dict into
a clean, consistently structured payload for PDF/CSV generators.
Never re-runs inference. Works purely from DB data.
"""
from typing import Dict, Any
from datetime import datetime


PREDICTION_LABELS = {
    "genuine_user":        "Genuine User",
    "fake_follower":       "Fake Follower",
    "social_spambot":      "Social Spambot",
    "traditional_spambot": "Traditional Spambot",
}

RISK_COLORS_HEX = {
    "genuine_user":        "#22c55e",
    "fake_follower":       "#f97316",
    "social_spambot":      "#ef4444",
    "traditional_spambot": "#f43f5e",
}


def _executive_summary(inv: Dict) -> str:
    pred = inv.get("prediction", "unknown")
    conf = inv.get("confidence", 0)
    username = inv.get("username", "unknown")
    risk = inv.get("risk_level", "")
    pct = round(conf * 100, 1)

    if pred == "genuine_user":
        return (
            f"This account (@{username}) has been assessed by the SpamBot.ai Hybrid AI system "
            f"and classified as a GENUINE USER with {pct}% ensemble confidence. "
            f"No significant bot-like behavioral anomalies were detected. "
            f"The account demonstrates organic engagement patterns, consistent posting behaviour, "
            f"and legitimate network characteristics."
        )
    elif pred == "fake_follower":
        return (
            f"This account (@{username}) exhibits behavioral signatures highly consistent with "
            f"FAKE FOLLOWER activity, detected at {pct}% ensemble confidence. "
            f"The account appears to exist primarily to inflate follower counts of other accounts "
            f"without generating meaningful engagement. Key indicators include extreme "
            f"follower/following imbalance and near-zero engagement ratios."
        )
    elif pred == "social_spambot":
        return (
            f"This account (@{username}) has been classified as a SOCIAL SPAMBOT with {pct}% "
            f"ensemble confidence. The account exhibits coordinated spam-like posting behaviour, "
            f"including high spam keyword density, automated URL/hashtag flooding, and "
            f"anomalous temporal activity patterns. Immediate review is recommended."
        )
    else:  # traditional_spambot
        return (
            f"This account (@{username}) displays behavioral signatures consistent with "
            f"TRADITIONAL SPAMBOT activity, detected at {pct}% ensemble confidence. "
            f"The account demonstrates classic automated bot patterns including burst posting, "
            f"extreme nighttime activity, and suspicious network topology. "
            f"This account poses a significant risk to platform integrity."
        )


def format_investigation(inv: Dict[str, Any]) -> Dict[str, Any]:
    """Returns a clean, render-ready report payload."""
    pred = inv.get("prediction", "unknown")
    conf = float(inv.get("confidence", 0))
    ts_raw = inv.get("created_at", "")

    # Parse timestamp
    try:
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")) if ts_raw else datetime.utcnow()
        ts_display = ts.strftime("%d %B %Y, %H:%M UTC")
        ts_filename = ts.strftime("%Y%m%d_%H%M%S")
    except Exception:
        ts_display = ts_raw
        ts_filename = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    username = inv.get("username", "unknown").lstrip("@")

    return {
        # Identity
        "username":         username,
        "username_display": f"@{username}",
        "platform":         inv.get("platform", "twitter").title(),
        "filename":         f"spambot_report_{username}_{ts_filename}.pdf",
        "csv_filename":     f"spambot_report_{username}_{ts_filename}.csv",

        # Classification
        "prediction":       pred,
        "prediction_label": PREDICTION_LABELS.get(pred, pred.replace("_", " ").title()),
        "confidence":       conf,
        "confidence_pct":   f"{round(conf * 100, 1)}%",
        "risk_level":       inv.get("risk_level", "Unknown Risk"),
        "risk_color":       RISK_COLORS_HEX.get(pred, "#94a3b8"),

        # Timing
        "timestamp":        ts_display,
        "ts_filename":      ts_filename,

        # Narrative
        "executive_summary":   _executive_summary(inv),
        "behavioral_summary":  inv.get("behavioral_summary", "No behavioral summary available."),
        "ensemble_narrative":  inv.get("ensemble_narrative", ""),

        # Structured intelligence
        "model_contributions": inv.get("model_contributions") or {},
        "top_factors":         inv.get("top_factors") or [],
        "semantic_signals":    inv.get("semantic_signals") or [],
        "graph_signals":       inv.get("graph_signals") or [],

        # Profile snapshot
        "profile": {
            "followers": inv.get("followers_count", "N/A"),
            "following": inv.get("following_count", "N/A"),
            "statuses":  inv.get("statuses_count", "N/A"),
            "bio":       inv.get("bio_snippet", ""),
        },

        # Debug / metadata
        "provider_source":  inv.get("provider_source", "unknown"),
        "latency_ms":       inv.get("latency_ms", "N/A"),
        "investigation_id": inv.get("id", ""),
    }
