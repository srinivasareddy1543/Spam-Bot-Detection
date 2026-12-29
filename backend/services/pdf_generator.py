"""
PDF Generator — Enterprise Forensic Investigation Report.
Uses ReportLab to produce a professional cybersecurity report with a light theme and dark blue headers.
"""
import os
import logging
from datetime import datetime
from typing import Dict, Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, Image, PageBreak
)

logger = logging.getLogger(__name__)

# --- Color Palette (Light Professional Theme with Dark Blue Headers) ---
C_HEADER_BG  = colors.HexColor("#0f172a") # Dark navy/blue
C_TITLE_BG   = colors.HexColor("#1e3a8a") # Deep blue
C_TEXT_DARK  = colors.HexColor("#1e293b")
C_MUTED      = colors.HexColor("#64748b")
C_BORDER     = colors.HexColor("#cbd5e1")
C_PANEL_BG   = colors.HexColor("#f8fafc")
C_GREEN      = colors.HexColor("#16a34a") # Genuine
C_ORANGE     = colors.HexColor("#ea580c") # Needs Review
C_RED        = colors.HexColor("#dc2626") # Bot

def _get_risk_style(prediction: str, review_required: bool) -> tuple:
    """Returns (Color, Label) based on prediction and confidence."""
    if review_required:
        return C_ORANGE, "NEEDS REVIEW"
    if prediction == "genuine_user":
        return C_GREEN, "GENUINE USER"
    elif prediction in ["fake_follower", "social_spambot", "traditional_spambot"]:
        return C_RED, "BOT DETECTED"
    return C_MUTED, prediction.replace("_", " ").upper()

def _build_styles():
    base = getSampleStyleSheet()
    styles = {}

    styles["title"] = ParagraphStyle(
        "title", fontSize=20, textColor=colors.white, fontName="Helvetica-Bold",
        spaceAfter=4, alignment=TA_LEFT
    )
    styles["subtitle"] = ParagraphStyle(
        "subtitle", fontSize=9, textColor=colors.HexColor("#38bdf8"), fontName="Helvetica",
        spaceAfter=2, alignment=TA_LEFT
    )
    styles["section_header"] = ParagraphStyle(
        "section_header", fontSize=12, textColor=C_TITLE_BG, fontName="Helvetica-Bold",
        spaceBefore=14, spaceAfter=8, alignment=TA_LEFT
    )
    styles["body"] = ParagraphStyle(
        "body", fontSize=9.5, textColor=C_TEXT_DARK, fontName="Helvetica",
        spaceAfter=4, leading=14, alignment=TA_LEFT
    )
    styles["body_bold"] = ParagraphStyle(
        "body_bold", fontSize=9.5, textColor=C_TEXT_DARK, fontName="Helvetica-Bold",
        spaceAfter=4, leading=14, alignment=TA_LEFT
    )
    styles["body_muted"] = ParagraphStyle(
        "body_muted", fontSize=8.5, textColor=C_MUTED, fontName="Helvetica",
        spaceAfter=3, leading=12, alignment=TA_LEFT
    )
    styles["mono"] = ParagraphStyle(
        "mono", fontSize=9, textColor=C_TEXT_DARK, fontName="Courier",
        spaceAfter=3, alignment=TA_LEFT
    )
    return styles

def generate_pdf(report_data: Dict[str, Any], output_path: str, shap_img_path: str = None) -> str:
    """
    Generates a professional forensic PDF report.
    Returns the path to the saved file.
    """
    styles = _build_styles()
    
    # Metadata extraction
    username = report_data.get("username", "unknown").lstrip("@")
    platform = report_data.get("platform", "twitter").title()
    prediction = report_data.get("prediction", "genuine_user")
    display_label = report_data.get("display_label", prediction.replace("_", " ").title())
    review_required = report_data.get("review_required", False)
    confidence = report_data.get("confidence", 0.0)
    risk_level = report_data.get("risk_level", "Unknown")
    timestamp = report_data.get("created_at") or datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    investigation_id = report_data.get("investigation_id", "N/A")
    
    # Format confidence percentage string
    confidence_str = f"{round(confidence * 100, 1)}%" if isinstance(confidence, float) else str(confidence)

    # Resolve risk theme color
    risk_color, status_label = _get_risk_style(prediction, review_required)

    story = []

    # ─────────────────────────────────────────────
    # COVER HEADER
    # ─────────────────────────────────────────────
    header_data = [[
        Paragraph("SpamBot<font color='#3b82f6'>.ai</font>", styles["title"]),
        Paragraph(f"<font color='#94a3b8'>Generated: {timestamp}</font>", styles["body_muted"]),
    ]]
    header_table = Table(header_data, colWidths=[120*mm, 60*mm])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_HEADER_BG),
        ("VALIGN",     (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN",      (1, 0), (1, 0),   "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",   (0, 0), (0, 0), 10),
        ("RIGHTPADDING",  (1, 0), (1, 0), 10),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 2))
    story.append(Paragraph("AI-Powered Social Media Bot Detection Platform", ParagraphStyle(
        "cover_sub", fontSize=8, textColor=colors.HexColor("#06b6d4"), fontName="Helvetica-Bold",
        spaceBefore=2, spaceAfter=8, alignment=TA_LEFT
    )))
    story.append(HRFlowable(width="100%", thickness=1, color=C_BORDER, spaceAfter=10, spaceBefore=4))

    # ─────────────────────────────────────────────
    # EXECUTIVE SUMMARY (Immediately after cover page)
    # ─────────────────────────────────────────────
    story.append(Paragraph("EXECUTIVE SUMMARY", styles["section_header"]))
    
    recommendation = "No suspicious automated behavior detected." if prediction == "genuine_user" else \
                     "Analyst review required. Monitor posting trends and restrict account access."
    if review_required:
        recommendation = "Low confidence detection. Require manual analyst review before action."

    summary_rows = [
        [Paragraph("<b>Account:</b>", styles["body"]), Paragraph(f"@{username} ({platform})", styles["body"])],
        [Paragraph("<b>Prediction:</b>", styles["body"]), Paragraph(display_label, styles["body_bold"])],
        [Paragraph("<b>Confidence:</b>", styles["body"]), Paragraph(confidence_str, styles["body"])],
        [Paragraph("<b>Risk Level:</b>", styles["body"]), Paragraph(f"<font color='{risk_color.hexval()}'><b>{risk_level}</b></font>", styles["body"])],
        [Paragraph("<b>Recommendation:</b>", styles["body"]), Paragraph(recommendation, styles["body"])],
        [Paragraph("<b>Analyst Notes:</b>", styles["body"]), Paragraph("Investigation generated automatically via XAI detection model. Real-world provider inputs parsed and evaluated for behavioral patterns.", styles["body_muted"])],
    ]
    summary_table = Table(summary_rows, colWidths=[40*mm, 140*mm])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), C_PANEL_BG),
        ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINELEFT", (0, 0), (0, -1), 4, risk_color), # Colored vertical bar on left
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # ─────────────────────────────────────────────
    # PROFILE INFORMATION
    # ─────────────────────────────────────────────
    story.append(Paragraph("PROFILE INFORMATION", styles["section_header"]))
    
    profile_data = report_data.get("profile") or {}
    verified_str = "Verified (Blue Badge)" if profile_data.get("verified") else "Unverified"
    
    profile_rows = [
        ["Platform", platform],
        ["Username", f"@{username}"],
        ["Followers Count", f"{profile_data.get('followers', 0):,}" if isinstance(profile_data.get('followers'), int) else str(profile_data.get('followers'))],
        ["Following Count", f"{profile_data.get('following', 0):,}" if isinstance(profile_data.get('following'), int) else str(profile_data.get('following'))],
        ["Posts/Tweets Count", f"{profile_data.get('statuses', 0):,}" if isinstance(profile_data.get('statuses'), int) else str(profile_data.get('statuses'))],
        ["Verified Status", verified_str],
        ["Biography", profile_data.get("bio", "No bio provided")],
        ["Profile Data Source", report_data.get("profile_source", "unknown")],
        ["Posts Data Source", report_data.get("posts_source", "unknown")],
    ]
    profile_table = Table(profile_rows, colWidths=[55*mm, 125*mm])
    profile_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("BACKGROUND", (0, 0), (0, -1), C_PANEL_BG),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(profile_table)
    story.append(Spacer(1, 10))

    # ─────────────────────────────────────────────
    # DETECTION RESULT
    # ─────────────────────────────────────────────
    story.append(Paragraph("DETECTION RESULT", styles["section_header"]))
    
    is_live = report_data.get("is_live_data", True)
    live_status_str = "LIVE DATA (Apify scraper provider verified)" if is_live else "DEMO/FALLBACK SIMULATION DATA"
    
    result_rows = [
        ["Prediction Category", prediction.replace("_", " ").title()],
        ["Display Label", display_label],
        ["Ensemble Confidence", confidence_str],
        ["Forensic Risk Level", risk_level],
        ["Manual Analyst Review Required", "YES (Confidence under 60%)" if review_required else "NO (High confidence determination)"],
        ["Live Data Verification Status", live_status_str]
    ]
    result_table = Table(result_rows, colWidths=[65*mm, 115*mm])
    result_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("BACKGROUND", (0, 0), (0, -1), C_PANEL_BG),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 10))

    # Page break to maintain professional document length and clean transitions
    story.append(PageBreak())

    # ─────────────────────────────────────────────
    # MODEL CONTRIBUTIONS
    # ─────────────────────────────────────────────
    story.append(Paragraph("MODEL CONTRIBUTIONS", styles["section_header"]))
    contribs = report_data.get("model_contributions") or {}
    
    catboost_pct = contribs.get("behavioral_catboost_pct", 0)
    bert_pct     = contribs.get("semantic_bert_pct", 0)
    gnn_pct      = contribs.get("structural_gnn_pct", 0)
    
    contrib_rows = [
        ["Model Classifier", "Contribution Percentage", "Role / Target Indicators"],
        ["Behavioral (CatBoost)", f"{catboost_pct}%", "Analyzes timeline metadata, posting ratios, age, and activity bursts."],
        ["Semantic (BERT)", f"{bert_pct}%", "Extracts language signals, sentiment, hashtag density, and URL flooding."],
        ["Structural (GNN)", f"{gnn_pct}%", "Inspects organic cluster patterns, node centralities, and follower relations."],
    ]
    contrib_table = Table(contrib_rows, colWidths=[50*mm, 40*mm, 90*mm])
    contrib_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("BACKGROUND", (0, 0), (-1, 0), C_HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (0, 0), (1, -1), "CENTER"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(contrib_table)
    story.append(Spacer(1, 12))

    # ─────────────────────────────────────────────
    # EXPLAINABLE AI ANALYSIS & SHAP
    # ─────────────────────────────────────────────
    story.append(Paragraph("EXPLAINABLE AI ANALYSIS (SHAP FEATURE IMPACT)", styles["section_header"]))
    
    # Embed Matplotlib generated chart
    if shap_img_path and os.path.exists(shap_img_path):
        try:
            story.append(Image(shap_img_path, width=160*mm, height=80*mm))
            story.append(Spacer(1, 4))
        except Exception as img_err:
            logger.error(f"Could not render SHAP image in PDF: {img_err}")
            story.append(Paragraph("<font color='red'>SHAP visualization unavailable.</font>", styles["body"]))
    else:
        story.append(Paragraph("No SHAP chart file generated or found.", styles["body_muted"]))
        story.append(Spacer(1, 4))

    # Features list below chart
    factors = report_data.get("top_factors") or []
    if factors:
        factor_rows = [["Feature Name", "Contribution Value", "Impact Direction"]]
        for f in factors:
            feat_name = f.get("feature", "unknown")
            contrib_val = f.get("contribution", 0.0)
            sign_str = f"+{contrib_val:.4f}" if contrib_val > 0 else f"{contrib_val:.4f}"
            impact = "Pushes toward Bot" if contrib_val > 0 else "Pushes toward Genuine"
            factor_rows.append([feat_name, sign_str, impact])
            
        factor_table = Table(factor_rows, colWidths=[65*mm, 45*mm, 70*mm])
        factor_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
            ("BACKGROUND", (0, 0), (-1, 0), C_PANEL_BG),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (1, 0), (1, -1), "RIGHT"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(factor_table)
    else:
        story.append(Paragraph("No specific SHAP contribution metrics available.", styles["body_muted"]))
    
    story.append(Spacer(1, 10))

    # ─────────────────────────────────────────────
    # BEHAVIORAL SUMMARY
    # ─────────────────────────────────────────────
    story.append(Paragraph("BEHAVIORAL SUMMARY", styles["section_header"]))
    summary_text = report_data.get("behavioral_summary") or "No behavioral narrative generated from the models."
    # Clean simple formatting
    summary_text = summary_text.replace("\n", "<br/>").replace("**", "")
    story.append(Paragraph(summary_text, styles["body"]))
    story.append(Spacer(1, 10))

    # ─────────────────────────────────────────────
    # LIVE DATA VERIFICATION
    # ─────────────────────────────────────────────
    story.append(Paragraph("LIVE DATA VERIFICATION", styles["section_header"]))
    
    ldv_data = report_data.get("live_data_verification") or {}
    posts_used = ldv_data.get("posts_used", 0)
    
    ldv_rows = [
        ["Live Followers Count", f"{ldv_data.get('follower_count', 0):,}" if isinstance(ldv_data.get('follower_count'), int) else str(ldv_data.get('follower_count'))],
        ["Live Following Count", f"{ldv_data.get('following_count', 0):,}" if isinstance(ldv_data.get('following_count'), int) else str(ldv_data.get('following_count'))],
        ["Fetched Posts Count", str(posts_used)],
        ["Profile Scraper Source", report_data.get("profile_source", "unknown")],
        ["Timeline Scraper Source", report_data.get("posts_source", "unknown")],
        ["Verified Real Live Data", "True" if is_live else "False (Demonstration Payload)"]
    ]
    ldv_table = Table(ldv_rows, colWidths=[65*mm, 115*mm])
    ldv_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, C_BORDER),
        ("BACKGROUND", (0, 0), (0, -1), C_PANEL_BG),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(ldv_table)
    story.append(Spacer(1, 10))

    # ─────────────────────────────────────────────
    # WARNINGS
    # ─────────────────────────────────────────────
    warnings = report_data.get("warnings") or []
    if warnings:
        story.append(Paragraph("INFERENCE WARNINGS", styles["section_header"]))
        for warn in warnings:
            story.append(Paragraph(f"⚠️ {warn}", ParagraphStyle("warn_style", fontSize=8.5, textColor=C_ORANGE, spaceAfter=3)))
        story.append(Spacer(1, 10))

    # ─────────────────────────────────────────────
    # CANVAS FOOTER BUILD
    # ─────────────────────────────────────────────
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=15*mm,
        leftMargin=15*mm,
        topMargin=15*mm,
        bottomMargin=20*mm,
    )

    def _page_decorations(canvas, doc):
        canvas.saveState()
        # Footer text
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(C_MUTED)
        
        # Left side
        canvas.drawString(15*mm, 10*mm, "Generated by SpamBot.ai | AI-Powered Social Media Bot Detection Platform")
        
        # Right side
        right_str = f"Timestamp: {timestamp} | Case ID: {investigation_id}"
        canvas.drawRightString(A4[0] - 15*mm, 10*mm, right_str)
        
        # Top running page index line
        canvas.restoreState()

    doc.build(story, onFirstPage=_page_decorations, onLaterPages=_page_decorations)
    logger.info(f"PDF compiled successfully: {output_path}")
    return output_path
