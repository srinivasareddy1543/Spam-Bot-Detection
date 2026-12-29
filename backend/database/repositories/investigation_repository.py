"""
Investigation Repository — CRUD operations for the investigations table.
All DB interaction must go through here, never directly in routes.
"""
import logging
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import desc, asc, or_
from database.models.investigation import Investigation
from database.models.prediction_history import PredictionHistory
from database.models.system_log import SystemLog

logger = logging.getLogger(__name__)


def save_investigation(db: Session, inference_result: Dict[str, Any]) -> Optional[Investigation]:
    """
    Persists a full inference result as an Investigation + PredictionHistory row.
    Safe: if DB fails, inference result is still returned to caller.
    """
    try:
        profile = inference_result.get("profile", {})
        debug   = inference_result.get("debug", {})

        model_contribs = inference_result.get("model_contributions") or {}
        if isinstance(model_contribs, dict):
            model_contribs = dict(model_contribs)
            ldv = inference_result.get("live_data_verification") or {}
            model_contribs["_verification_metadata"] = {
                "verified": bool(ldv.get("verified", False)),
                "posts_used": int(ldv.get("fetched_posts_count", inference_result.get("debug", {}).get("posts_used", 0) or 0)),
                "profile_source": str(ldv.get("profile_source", inference_result.get("profile_source", "unknown"))),
                "posts_source": str(ldv.get("posts_source", inference_result.get("posts_source", "unknown"))),
                "is_live_data": bool(ldv.get("is_live_data", inference_result.get("is_live_data", False)))
            }

        investigation = Investigation(
            username                 = inference_result.get("username", "unknown").lstrip("@"),
            platform                 = profile.get("platform", "twitter"),
            prediction               = inference_result.get("prediction", "unknown"),
            confidence               = float(inference_result.get("confidence", 0)),
            risk_level               = inference_result.get("risk_level", "Unknown"),
            raw_prediction           = inference_result.get("raw_prediction"),
            raw_confidence           = float(inference_result.get("raw_confidence")) if inference_result.get("raw_confidence") is not None else None,
            calibrated_display_label = inference_result.get("calibrated_display_label"),
            display_confidence       = float(inference_result.get("display_confidence")) if inference_result.get("display_confidence") is not None else None,
            review_required          = 1 if (inference_result.get("review_required") or inference_result.get("analyst_review_status")) else 0,
            model_contributions      = model_contribs,
            top_factors              = inference_result.get("top_factors"),
            semantic_signals         = inference_result.get("semantic_signals"),
            graph_signals            = inference_result.get("graph_signals"),
            behavioral_summary       = inference_result.get("behavioral_summary", "")[:2000],
            ensemble_narrative       = inference_result.get("ensemble_narrative", ""),
            followers_count          = profile.get("followers_count"),
            following_count          = profile.get("following_count"),
            statuses_count           = profile.get("statuses_count"),
            bio_snippet              = (profile.get("bio") or "")[:300],
            provider_source          = debug.get("provider_used", profile.get("source")),
            latency_ms               = debug.get("latency_ms"),
        )
        db.add(investigation)
        db.flush()  # get the ID before commit

        # Also write lightweight history row
        history = PredictionHistory(
            investigation_id = investigation.id,
            username         = investigation.username,
            platform         = investigation.platform,
            prediction       = investigation.prediction,
            confidence       = investigation.confidence,
            risk_level       = investigation.risk_level,
            provider_source  = investigation.provider_source,
        )
        db.add(history)

        # System log entry
        log_entry = SystemLog(
            level    = "INFO",
            event    = "live_inference_saved",
            message  = f"{investigation.prediction} @ {investigation.confidence:.2%}",
            username = investigation.username,
        )
        db.add(log_entry)

        logger.info(f"Investigation saved: @{investigation.username} → {investigation.prediction}")
        return investigation

    except Exception as e:
        logger.error(f"Failed to save investigation: {e}")
        return None  # Don't crash inference pipeline


def get_investigations(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    prediction_filter: Optional[str] = None,
    search: Optional[str] = None,
    sort_by: str = "created_at",
    sort_dir: str = "desc",
) -> Dict[str, Any]:
    """Returns paginated investigation history with filtering."""
    query = db.query(Investigation)

    if prediction_filter:
        query = query.filter(Investigation.prediction == prediction_filter)

    if search:
        query = query.filter(
            or_(
                Investigation.username.ilike(f"%{search}%"),
                Investigation.prediction.ilike(f"%{search}%"),
            )
        )

    total = query.count()

    sort_col = getattr(Investigation, sort_by, Investigation.created_at)
    if sort_dir == "asc":
        query = query.order_by(asc(sort_col))
    else:
        query = query.order_by(desc(sort_col))

    rows = query.offset(offset).limit(limit).all()
    return {
        "total": total,
        "items": [r.to_dict() for r in rows],
        "page": offset // limit + 1 if limit else 1,
    }


def get_investigation_by_id(db: Session, investigation_id: str) -> Optional[Dict]:
    row = db.query(Investigation).filter(Investigation.id == investigation_id).first()
    return row.to_dict() if row else None


def get_history_stats(db: Session) -> Dict[str, Any]:
    """Returns aggregate statistics for the dashboard."""
    total = db.query(Investigation).count()
    bot_count = db.query(Investigation).filter(
        Investigation.prediction != "genuine_user"
    ).count()
    genuine_count = db.query(Investigation).filter(
        Investigation.prediction == "genuine_user"
    ).count()

    # Count by type
    from sqlalchemy import func
    by_type = db.query(
        Investigation.prediction, func.count(Investigation.id)
    ).group_by(Investigation.prediction).all()

    return {
        "total_investigations": total,
        "bot_count": bot_count,
        "genuine_count": genuine_count,
        "by_type": {row[0]: row[1] for row in by_type},
    }
