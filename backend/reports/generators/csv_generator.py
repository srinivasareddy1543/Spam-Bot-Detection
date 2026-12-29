"""
CSV Generator — structured export for single and bulk investigations.
"""
import os
import csv
import io
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

EXPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")

# Fields included in every CSV row
CSV_FIELDS = [
    "investigation_id", "username", "platform",
    "prediction", "prediction_label", "confidence_pct", "risk_level",
    "timestamp", "provider_source", "latency_ms",
    "followers", "following", "statuses",
    "catboost_pct", "bert_pct", "gnn_pct",
    "top_factor_1", "top_factor_1_contrib",
    "top_factor_2", "top_factor_2_contrib",
    "top_factor_3", "top_factor_3_contrib",
    "semantic_signal_count", "graph_signal_count",
    "executive_summary",
]


def _flatten_formatted(formatted: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten a formatted investigation report into a single CSV row dict."""
    contribs = formatted.get("model_contributions", {})
    factors  = formatted.get("top_factors", [])
    profile  = formatted.get("profile", {})

    row = {
        "investigation_id":   formatted.get("investigation_id", ""),
        "username":           formatted.get("username_display", ""),
        "platform":           formatted.get("platform", ""),
        "prediction":         formatted.get("prediction", ""),
        "prediction_label":   formatted.get("prediction_label", ""),
        "confidence_pct":     formatted.get("confidence_pct", ""),
        "risk_level":         formatted.get("risk_level", ""),
        "timestamp":          formatted.get("timestamp", ""),
        "provider_source":    formatted.get("provider_source", ""),
        "latency_ms":         formatted.get("latency_ms", ""),
        "followers":          profile.get("followers", ""),
        "following":          profile.get("following", ""),
        "statuses":           profile.get("statuses", ""),
        "catboost_pct":       contribs.get("behavioral_catboost_pct", ""),
        "bert_pct":           contribs.get("semantic_bert_pct", ""),
        "gnn_pct":            contribs.get("structural_gnn_pct", ""),
        "top_factor_1":       factors[0].get("feature", "") if len(factors) > 0 else "",
        "top_factor_1_contrib": factors[0].get("contribution", "") if len(factors) > 0 else "",
        "top_factor_2":       factors[1].get("feature", "") if len(factors) > 1 else "",
        "top_factor_2_contrib": factors[1].get("contribution", "") if len(factors) > 1 else "",
        "top_factor_3":       factors[2].get("feature", "") if len(factors) > 2 else "",
        "top_factor_3_contrib": factors[2].get("contribution", "") if len(factors) > 2 else "",
        "semantic_signal_count": len(formatted.get("semantic_signals", [])),
        "graph_signal_count":    len(formatted.get("graph_signals", [])),
        "executive_summary":     formatted.get("executive_summary", "")[:500],
    }
    return row


def generate_csv_single(formatted: Dict[str, Any], output_path: str = None) -> str:
    """Generates a CSV for a single investigation. Returns path."""
    os.makedirs(EXPORT_DIR, exist_ok=True)
    if not output_path:
        output_path = os.path.join(EXPORT_DIR, formatted["csv_filename"])

    row = _flatten_formatted(formatted)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerow(row)

    logger.info(f"CSV (single) generated: {output_path}")
    return output_path


def generate_csv_bulk(formatted_list: List[Dict[str, Any]], output_path: str = None) -> str:
    """Generates a CSV for multiple investigations (bulk history export)."""
    os.makedirs(EXPORT_DIR, exist_ok=True)
    from datetime import datetime
    if not output_path:
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(EXPORT_DIR, f"spambot_history_export_{ts}.csv")

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for formatted in formatted_list:
            writer.writerow(_flatten_formatted(formatted))

    logger.info(f"CSV (bulk, {len(formatted_list)} rows) generated: {output_path}")
    return output_path


def generate_csv_bytes(formatted: Dict[str, Any]) -> bytes:
    """Returns CSV content as bytes for direct streaming (no disk write)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerow(_flatten_formatted(formatted))
    return buf.getvalue().encode("utf-8")


def generate_bulk_csv_bytes(formatted_list: List[Dict[str, Any]]) -> bytes:
    """Returns bulk CSV content as bytes for direct streaming."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for formatted in formatted_list:
        writer.writerow(_flatten_formatted(formatted))
    return buf.getvalue().encode("utf-8")
