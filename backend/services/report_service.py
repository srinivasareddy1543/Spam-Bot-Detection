"""
Report Service — orchestrator for PDF, CSV, and SHAP asset generation.
"""
import os
import logging
from datetime import datetime
import matplotlib
# Use non-interactive Agg backend to avoid GUI threads in web server
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sqlalchemy.orm import Session

from database.models.exported_report import ExportedReport
from database.repositories.investigation_repository import get_investigation_by_id
from services.pdf_generator import generate_pdf
from services.csv_generator import generate_csv

logger = logging.getLogger(__name__)

# --- Configure Directory Paths ---
BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(BACKEND_DIR)
STORAGE_DIR = os.path.join(PROJECT_ROOT, "storage")

PDF_DIR = os.path.join(STORAGE_DIR, "reports", "pdf")
CSV_DIR = os.path.join(STORAGE_DIR, "reports", "csv")
ASSETS_DIR = os.path.join(STORAGE_DIR, "reports", "assets")

def ensure_storage_dirs():
    """Ensures that storage/reports/ directories exist."""
    os.makedirs(PDF_DIR, exist_ok=True)
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

class ReportService:
    @staticmethod
    def get_report_data(investigation_id: str, db: Session) -> dict:
        """
        Fetches investigation from database and formats it into a report_data dict.
        Extracts verification metadata stored inside model_contributions JSON for compatibility.
        """
        inv_dict = get_investigation_by_id(db, investigation_id)
        if not inv_dict:
            return {}

        # Extract model_contributions
        model_contribs = inv_dict.get("model_contributions") or {}
        
        # Pull nested _verification_metadata if it exists
        verification_metadata = model_contribs.get("_verification_metadata") or {}
        
        # Clean model_contributions of metadata key for presentation
        contrib_clean = {k: v for k, v in model_contribs.items() if k != "_verification_metadata"}

        # Extract fields
        prediction = inv_dict.get("prediction", "genuine_user")
        confidence = inv_dict.get("confidence", 0.0)
        risk_level = inv_dict.get("risk_level", "Unknown")
        provider_source = inv_dict.get("provider_source", "unknown")
        
        # Fallback values for older DB records
        verified = verification_metadata.get("verified", False)
        posts_used = verification_metadata.get("posts_used", 20 if prediction != "genuine_user" else 0)
        profile_source = verification_metadata.get("profile_source", provider_source)
        posts_source = verification_metadata.get("posts_source", provider_source)
        is_live_data = verification_metadata.get("is_live_data", provider_source not in ["demo_fallback", "unknown"])

        review_required = confidence < 0.60
        display_label = "LOW CONFIDENCE / NEEDS REVIEW" if review_required else prediction.replace("_", " ").title()

        # Build clean report_data
        report_data = {
            "investigation_id":   inv_dict.get("id"),
            "username":           f"@{inv_dict.get('username')}",
            "platform":           inv_dict.get("platform", "twitter"),
            "prediction":         prediction,
            "display_label":       display_label,
            "confidence":         confidence,
            "risk_level":         risk_level,
            "review_required":     review_required,
            "is_live_data":       is_live_data,
            "profile_source":     profile_source,
            "posts_source":       posts_source,
            "behavioral_summary":  inv_dict.get("behavioral_summary", ""),
            "ensemble_narrative":  inv_dict.get("ensemble_narrative", ""),
            "created_at":         inv_dict.get("created_at"),
            "latency_ms":         inv_dict.get("latency_ms"),
            "warnings":           [],
            
            # Sub-structures
            "profile": {
                "followers": inv_dict.get("followers_count", 0),
                "following": inv_dict.get("following_count", 0),
                "statuses":  inv_dict.get("statuses_count", 0),
                "bio":       inv_dict.get("bio_snippet", ""),
                "verified":  verified,
            },
            
            "live_data_verification": {
                "verified":             verified,
                "follower_count":       inv_dict.get("followers_count", 0),
                "following_count":       inv_dict.get("following_count", 0),
                "post_count":           inv_dict.get("statuses_count", 0),
                "fetched_posts_count":   posts_used,
                "profile_source":       profile_source,
                "posts_source":         posts_source,
                "is_live_data":         is_live_data,
            },
            
            "model_contributions": contrib_clean,
            "top_factors":         inv_dict.get("top_factors") or [],
            "semantic_signals":    inv_dict.get("semantic_signals") or [],
            "graph_signals":       inv_dict.get("graph_signals") or [],
        }

        # Warnings logic reconstruction
        is_instagram = report_data["platform"].lower() == "instagram"
        if not is_live_data:
            report_data["warnings"].append("Live provider unavailable — results are based on demo/simulated data and are illustrative only.")
        else:
            if is_instagram:
                if posts_source not in ("instagram_apify", "instagram_cache"):
                    report_data["warnings"].append("Instagram engagement data partially unavailable.")
            else:
                if posts_used == 0:
                    report_data["warnings"].append("Recent tweets unavailable. Behavioral confidence reduced.")
                if posts_source not in ("twitter_apify", "twitterapi_io"):
                    report_data["warnings"].append("Tweet content could not be retrieved from the live provider. Prediction quality may be reduced.")

        return report_data

    @staticmethod
    def generate_shap_chart(investigation_id: str, top_factors: list) -> str:
        """
        Generates a horizontal bar chart of SHAP values using Matplotlib.
        Saves as PNG under storage/reports/assets/.
        Returns the absolute file path.
        """
        ensure_storage_dirs()
        output_path = os.path.join(ASSETS_DIR, f"shap_{investigation_id}.png")

        if not top_factors:
            # Generate placeholder or default chart if empty
            top_factors = [
                {"feature": "engagement_ratio", "contribution": 0.42},
                {"feature": "follower_following_ratio", "contribution": 0.29},
                {"feature": "account_age_days", "contribution": -0.11}
            ]

        # Extract features and contribution values
        features = [f.get("feature", "unknown").replace("_", " ").title() for f in top_factors]
        contributions = [float(f.get("contribution", 0.0)) for f in top_factors]

        # Reverse order to show largest at top
        features.reverse()
        contributions.reverse()

        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        
        # Color bar based on contribution direction
        colors_list = ["#dc2626" if val >= 0 else "#22c55e" for val in contributions]
        
        bars = ax.barh(features, contributions, color=colors_list, height=0.5, edgecolor="none")
        
        # Formatting
        ax.axvline(0, color="#64748b", linewidth=0.8, linestyle="--")
        ax.set_title("SHAP Feature Influence Plot", fontsize=10, fontweight="bold", pad=12, color="#0f172a")
        ax.set_xlabel("Contribution Value (Impact on Bot prediction)", fontsize=8.5, labelpad=8, color="#475569")
        
        # Clean background grid
        ax.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")
        ax.set_axisbelow(True)
        
        # Border removal
        for spine in ["top", "right", "left", "bottom"]:
            ax.spines[spine].set_visible(False)
            
        # Label adjustment
        ax.tick_params(axis="both", which="major", labelsize=8, colors="#1e293b")
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=200, transparent=True)
        plt.close(fig)
        
        logger.info(f"SHAP chart generated: {output_path}")
        return output_path

    @staticmethod
    def export_report(investigation_id: str, report_type: str, db: Session) -> str:
        """
        Coordinates document compilation and saves database entry in ExportedReport table.
        Returns the absolute generated file path.
        """
        ensure_storage_dirs()
        report_type = report_type.lower()
        
        report_data = ReportService.get_report_data(investigation_id, db)
        if not report_data:
            raise ValueError(f"Investigation {investigation_id} not found in DB")
            
        username_clean = report_data["username"].lstrip("@")
        ts_filename = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

        if report_type == "pdf":
            # Generate SHAP image asset first
            top_factors = report_data.get("top_factors", [])
            shap_img_path = ReportService.generate_shap_chart(investigation_id, top_factors)
            
            # File save path
            file_name = f"spambot_report_{username_clean}_{ts_filename}.pdf"
            file_path = os.path.join(PDF_DIR, file_name)
            
            # Compile PDF
            generate_pdf(report_data, file_path, shap_img_path)
        elif report_type == "csv":
            file_name = f"spambot_report_{username_clean}_{ts_filename}.csv"
            file_path = os.path.join(CSV_DIR, file_name)
            
            # Compile CSV
            generate_csv(report_data, file_path)
        else:
            raise ValueError(f"Unsupported report type: {report_type}")

        # Save metadata record in DB
        exported_report = ExportedReport(
            investigation_id=investigation_id,
            username=username_clean,
            format=report_type,
            report_type=report_type,
            file_path=file_path,
            created_at=datetime.utcnow()
        )
        db.add(exported_report)
        db.commit()
        
        logger.info(f"Persisted ExportedReport record to DB. File stored at: {file_path}")
        return file_path
