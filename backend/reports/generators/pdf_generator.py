"""
PDF Generator — Enterprise Forensic Investigation Report.
Uses ReportLab to produce a professional dark-themed cybersecurity PDF.
"""
import os
import io
import logging
from datetime import datetime
from typing import Dict, Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether
)
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.graphics import renderPDF

logger = logging.getLogger(__name__)

# --- Color Palette (Dark Cybersecurity Theme) ---
C_BG_DARK    = colors.HexColor("#0f172a")
C_BG_PANEL   = colors.HexColor("#1e293b")
C_ACCENT     = colors.HexColor("#3b82f6")
C_ACCENT2    = colors.HexColor("#06b6d4")
C_WHITE      = colors.HexColor("#f8fafc")
C_MUTED      = colors.HexColor("#94a3b8")
C_BORDER     = colors.HexColor("#334155")
C_GREEN      = colors.HexColor("#22c55e")
C_ORANGE     = colors.HexColor("#f97316")
C_RED        = colors.HexColor("#ef4444")
C_ROSE       = colors.HexColor("#f43f5e")

EXPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exports")


def _risk_color(prediction: str) -> Any:
    mapping = {
        "genuine_user":        C_GREEN,
        "fake_follower":       C_ORANGE,
        "social_spambot":      C_RED,
        "traditional_spambot": C_ROSE,
    }
    return mapping.get(prediction, C_MUTED)


def _build_styles():
    base = getSampleStyleSheet()
    styles = {}

    styles["title"] = ParagraphStyle(
        "title", fontSize=22, textColor=C_WHITE, fontName="Helvetica-Bold",
        spaceAfter=4, alignment=TA_LEFT
    )
    styles["subtitle"] = ParagraphStyle(
        "subtitle", fontSize=10, textColor=C_ACCENT2, fontName="Helvetica",
        spaceAfter=2, alignment=TA_LEFT
    )
    styles["section_header"] = ParagraphStyle(
        "section_header", fontSize=11, textColor=C_ACCENT, fontName="Helvetica-Bold",
        spaceBefore=12, spaceAfter=6, alignment=TA_LEFT
    )
    styles["body"] = ParagraphStyle(
        "body", fontSize=9, textColor=C_WHITE, fontName="Helvetica",
        spaceAfter=4, leading=14, alignment=TA_LEFT
    )
    styles["body_muted"] = ParagraphStyle(
        "body_muted", fontSize=8, textColor=C_MUTED, fontName="Helvetica",
        spaceAfter=3, leading=12, alignment=TA_LEFT
    )
    styles["mono"] = ParagraphStyle(
        "mono", fontSize=9, textColor=C_ACCENT2, fontName="Courier",
        spaceAfter=3, alignment=TA_LEFT
    )
    styles["caption"] = ParagraphStyle(
        "caption", fontSize=7, textColor=C_MUTED, fontName="Helvetica",
        spaceAfter=2, alignment=TA_CENTER
    )
    return styles


def _confidence_bar_drawing(confidence: float, risk_color: Any, width=120, height=12) -> Drawing:
    """Creates a horizontal confidence bar."""
    d = Drawing(width, height)
    # Background track
    d.add(Rect(0, 2, width, height - 4, fillColor=C_BORDER, strokeColor=None))
    # Fill bar
    fill_w = confidence * width
    d.add(Rect(0, 2, fill_w, height - 4, fillColor=risk_color, strokeColor=None))
    return d


def _section_divider():
    return HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceAfter=8, spaceBefore=4)


def generate_pdf(formatted: Dict[str, Any], output_path: str = None) -> str:
    """
    Generates a professional forensic PDF report.
    Returns the path to the saved file.
    """
    os.makedirs(EXPORT_DIR, exist_ok=True)

    if not output_path:
        output_path = os.path.join(EXPORT_DIR, formatted["filename"])

    styles = _build_styles()
    pred = formatted["prediction"]
    risk_col = _risk_color(pred)

    story = []

    # ─────────────────────────────────────────────
    # COVER HEADER
    # ─────────────────────────────────────────────
    header_data = [[
        Paragraph("SpamBot<font color='#3b82f6'>.ai</font>", styles["title"]),
        Paragraph(f"<font color='#94a3b8'>Generated: {formatted['timestamp']}</font>", styles["body_muted"]),
    ]]
    header_table = Table(header_data, colWidths=[120*mm, 60*mm])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_BG_DARK),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",      (1, 0), (1, 0),   "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (0, 0), 8),
    ]))
    story.append(header_table)
    story.append(Paragraph("HYBRID AI FORENSIC INTELLIGENCE REPORT", ParagraphStyle(
        "cover_sub", fontSize=8, textColor=C_ACCENT2, fontName="Helvetica-Bold",
        spaceBefore=2, spaceAfter=12, alignment=TA_LEFT
    )))
    story.append(_section_divider())

    # ─────────────────────────────────────────────
    # CLASSIFICATION BANNER
    # ─────────────────────────────────────────────
    banner_data = [[
        Paragraph(f"TARGET: {formatted['username_display']}", ParagraphStyle(
            "banner_user", fontSize=16, textColor=C_WHITE, fontName="Helvetica-Bold", alignment=TA_LEFT
        )),
        Paragraph(
            f"<font color='{formatted['risk_color']}'>{formatted['prediction_label'].upper()}</font>",
            ParagraphStyle("banner_pred", fontSize=14, fontName="Helvetica-Bold", alignment=TA_RIGHT)
        ),
    ]]
    banner_tbl = Table(banner_data, colWidths=[100*mm, 80*mm])
    banner_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_BG_PANEL),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",   (0, 0), (0, 0),   10),
        ("RIGHTPADDING",  (1, 0), (1, 0),   10),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("LINEBELOW",     (0, 0), (-1, 0),  1, risk_col),
    ]))
    story.append(banner_tbl)
    story.append(Spacer(1, 8))

    # ─────────────────────────────────────────────
    # METADATA TABLE
    # ─────────────────────────────────────────────
    story.append(Paragraph("■  CASE METADATA", styles["section_header"]))

    conf_pct = round(formatted["confidence"] * 100, 1)
    meta_rows = [
        ["Field", "Value"],
        ["Username",         formatted["username_display"]],
        ["Platform",         formatted["platform"]],
        ["Classification",   formatted["prediction_label"]],
        ["Risk Level",       formatted["risk_level"]],
        ["Confidence",       formatted["confidence_pct"]],
        ["Provider Source",  formatted["provider_source"]],
        ["Inference Latency", f"{formatted['latency_ms']} ms"],
        ["Report Generated", formatted["timestamp"]],
        ["Investigation ID", formatted["investigation_id"][:16] + "..."],
    ]

    meta_table = Table(meta_rows, colWidths=[55*mm, 125*mm])
    meta_style = TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0),  C_ACCENT),
        ("TEXTCOLOR",     (0, 0), (-1, 0),  C_WHITE),
        ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("BACKGROUND",    (0, 1), (-1, -1), C_BG_PANEL),
        ("TEXTCOLOR",     (0, 1), (0, -1),  C_MUTED),
        ("TEXTCOLOR",     (1, 1), (1, -1),  C_WHITE),
        ("FONTNAME",      (1, 1), (1, -1),  "Helvetica"),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [C_BG_PANEL, colors.HexColor("#263347")]),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("GRID",          (0, 0), (-1, -1), 0.3, C_BORDER),
    ])
    meta_table.setStyle(meta_style)
    story.append(meta_table)
    story.append(Spacer(1, 12))

    # ─────────────────────────────────────────────
    # CONFIDENCE BAR
    # ─────────────────────────────────────────────
    story.append(Paragraph("■  ENSEMBLE CONFIDENCE", styles["section_header"]))
    conf_data = [[
        Paragraph("Confidence Score", styles["body_muted"]),
        _confidence_bar_drawing(formatted["confidence"], risk_col, width=140, height=14),
        Paragraph(f"<font color='{formatted['risk_color']}'><b>{conf_pct}%</b></font>",
                  ParagraphStyle("conf_pct", fontSize=11, fontName="Helvetica-Bold", alignment=TA_LEFT)),
    ]]
    conf_table = Table(conf_data, colWidths=[40*mm, 100*mm, 40*mm])
    conf_table.setStyle(TableStyle([
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ("BACKGROUND",    (0, 0), (-1, -1), C_BG_PANEL),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (0, 0),   8),
    ]))
    story.append(conf_table)
    story.append(Spacer(1, 12))

    # ─────────────────────────────────────────────
    # EXECUTIVE SUMMARY
    # ─────────────────────────────────────────────
    story.append(_section_divider())
    story.append(Paragraph("■  EXECUTIVE SUMMARY", styles["section_header"]))
    story.append(Paragraph(formatted["executive_summary"], styles["body"]))
    story.append(Spacer(1, 8))

    # ─────────────────────────────────────────────
    # ENSEMBLE CONTRIBUTIONS
    # ─────────────────────────────────────────────
    story.append(_section_divider())
    story.append(Paragraph("■  ENSEMBLE MODEL CONTRIBUTIONS", styles["section_header"]))

    contribs = formatted.get("model_contributions", {})
    if contribs:
        contrib_rows = [["Model Component", "Contribution %", "Visual"]]
        for key, val in contribs.items():
            label = key.replace("_pct", "").replace("_", " ").title()
            bar = _confidence_bar_drawing(val / 100, C_ACCENT, width=80, height=8)
            contrib_rows.append([label, f"{val}%", bar])

        ctbl = Table(contrib_rows, colWidths=[70*mm, 30*mm, 80*mm])
        ctbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  C_ACCENT),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  C_WHITE),
            ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("BACKGROUND",    (0, 1), (-1, -1), C_BG_PANEL),
            ("TEXTCOLOR",     (0, 1), (-1, -1), C_WHITE),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [C_BG_PANEL, colors.HexColor("#263347")]),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
            ("GRID",          (0, 0), (-1, -1), 0.3, C_BORDER),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(ctbl)
    else:
        story.append(Paragraph("No ensemble data available.", styles["body_muted"]))

    story.append(Spacer(1, 12))

    # ─────────────────────────────────────────────
    # SHAP TOP BEHAVIORAL FACTORS
    # ─────────────────────────────────────────────
    story.append(_section_divider())
    story.append(Paragraph("■  TOP SHAP BEHAVIORAL FACTORS", styles["section_header"]))

    factors = formatted.get("top_factors", [])
    if factors:
        shap_rows = [["Feature", "SHAP Contribution", "Direction"]]
        for f in factors[:6]:
            feat  = f.get("feature", "").replace("_", " ").title()
            contrib = f.get("contribution", 0)
            direction = "→ BOT" if contrib > 0 else "→ GENUINE"
            dir_color = "#ef4444" if contrib > 0 else "#22c55e"
            shap_rows.append([
                feat,
                f"{contrib:+.4f}",
                Paragraph(f"<font color='{dir_color}'><b>{direction}</b></font>",
                          ParagraphStyle("dir", fontSize=8, fontName="Helvetica-Bold")),
            ])

        shap_tbl = Table(shap_rows, colWidths=[80*mm, 40*mm, 60*mm])
        shap_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  colors.HexColor("#7c3aed")),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  C_WHITE),
            ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("BACKGROUND",    (0, 1), (-1, -1), C_BG_PANEL),
            ("TEXTCOLOR",     (1, 1), (1, -1),  C_ACCENT2),
            ("FONTNAME",      (1, 1), (1, -1),  "Courier"),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [C_BG_PANEL, colors.HexColor("#263347")]),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
            ("GRID",          (0, 0), (-1, -1), 0.3, C_BORDER),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(shap_tbl)
    else:
        story.append(Paragraph("No SHAP factors available.", styles["body_muted"]))

    story.append(Spacer(1, 12))

    # ─────────────────────────────────────────────
    # SEMANTIC & GRAPH SIGNALS
    # ─────────────────────────────────────────────
    sem_signals = formatted.get("semantic_signals", [])
    graph_signals = formatted.get("graph_signals", [])

    if sem_signals or graph_signals:
        story.append(_section_divider())
        story.append(Paragraph("■  THREAT SIGNALS", styles["section_header"]))

        all_signals = (
            [{"type": "Semantic", **s} for s in sem_signals] +
            [{"type": "Graph",    **s} for s in graph_signals]
        )
        sig_rows = [["Type", "Signal", "Value", "Severity"]]
        sev_colors = {"high": "#ef4444", "medium": "#f97316", "low": "#eab308"}
        for s in all_signals:
            sev = s.get("severity", "low")
            sig_rows.append([
                s.get("type"),
                s.get("signal", "").replace("_", " ").title(),
                str(s.get("value", "")),
                Paragraph(
                    f"<font color='{sev_colors.get(sev, \"#94a3b8\")}'><b>{sev.upper()}</b></font>",
                    ParagraphStyle("sev", fontSize=8, fontName="Helvetica-Bold")
                ),
            ])

        sig_tbl = Table(sig_rows, colWidths=[25*mm, 65*mm, 35*mm, 55*mm])
        sig_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0),  colors.HexColor("#0e7490")),
            ("TEXTCOLOR",     (0, 0), (-1, 0),  C_WHITE),
            ("FONTNAME",      (0, 0), (-1, 0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0, 0), (-1, -1), 8),
            ("BACKGROUND",    (0, 1), (-1, -1), C_BG_PANEL),
            ("TEXTCOLOR",     (0, 1), (-1, -1), C_WHITE),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [C_BG_PANEL, colors.HexColor("#263347")]),
            ("TOPPADDING",    (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING",   (0, 0), (-1, -1), 8),
            ("GRID",          (0, 0), (-1, -1), 0.3, C_BORDER),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(sig_tbl)
        story.append(Spacer(1, 12))

    # ─────────────────────────────────────────────
    # BEHAVIORAL SUMMARY (AI Narrative)
    # ─────────────────────────────────────────────
    story.append(_section_divider())
    story.append(Paragraph("■  AI BEHAVIORAL ANALYSIS", styles["section_header"]))
    summary_text = (formatted.get("behavioral_summary") or "").replace("\n", "<br/>").replace("**", "")
    story.append(Paragraph(summary_text, styles["body"]))
    story.append(Spacer(1, 12))

    # ─────────────────────────────────────────────
    # FOOTER
    # ─────────────────────────────────────────────
    story.append(_section_divider())
    footer_data = [[
        Paragraph("SpamBot.ai — Hybrid AI Cybersecurity Intelligence Platform", styles["body_muted"]),
        Paragraph(f"CONFIDENTIAL — {formatted['timestamp']}", styles["body_muted"]),
    ]]
    footer_tbl = Table(footer_data, colWidths=[120*mm, 60*mm])
    footer_tbl.setStyle(TableStyle([
        ("ALIGN",  (1, 0), (1, 0), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(footer_tbl)

    # ─────────────────────────────────────────────
    # BUILD PDF
    # ─────────────────────────────────────────────
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=15*mm,
        leftMargin=15*mm,
        topMargin=12*mm,
        bottomMargin=12*mm,
    )

    def _page_background(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(C_BG_DARK)
        canvas.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
        canvas.restoreState()

    doc.build(story, onFirstPage=_page_background, onLaterPages=_page_background)
    logger.info(f"PDF generated: {output_path}")
    return output_path
