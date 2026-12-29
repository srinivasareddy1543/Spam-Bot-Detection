# """
# Report Export API Routes.
# GET /api/reports/pdf/{investigation_id}
# GET /api/reports/csv/{investigation_id}
# GET /api/reports/view/{investigation_id}
# GET /api/reports/stats
# GET /api/reports
# """
# import os
# import logging
# from fastapi import APIRouter, HTTPException
# from fastapi.responses import FileResponse, JSONResponse
# from database.connection import get_db
# from services.report_service import ReportService

# router = APIRouter(prefix="/api/reports", tags=["Report Export"])
# logger = logging.getLogger(__name__)

# @router.get("/view/{investigation_id}")
# async def view_report_json(investigation_id: str):
#     """
#     Returns structured report JSON without generating files on disk.
#     Used for frontend preview modal.
#     """
#     try:
#         with get_db() as db:
#             report_data = ReportService.get_report_data(investigation_id, db)
            
#         if not report_data:
#             raise HTTPException(status_code=404, detail=f"Investigation {investigation_id} not found")
            
#         return {
#             "investigation_id": report_data["investigation_id"],
#             "platform":         report_data["platform"],
#             "username":         report_data["username"],
#             "prediction":       report_data["prediction"],
#             "confidence":       report_data["confidence"],
#             "risk_level":       report_data["risk_level"],
#             "report_data":       report_data
#         }
#     except HTTPException:
#         raise
#     except Exception as e:
#         logger.error(f"Error compiling report JSON preview: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

# @router.get("/pdf/{investigation_id}")
# async def export_pdf(investigation_id: str):
#     """
#     Generates and downloads a forensic PDF report.
#     Catches errors to prevent crash.
#     """
#     try:
#         with get_db() as db:
#             pdf_path = ReportService.export_report(investigation_id, "pdf", db)
            
#         if not os.path.exists(pdf_path):
#             raise FileNotFoundError("PDF file was not written successfully")
            
#         return FileResponse(
#             path=pdf_path,
#             media_type="application/pdf",
#             filename=os.path.basename(pdf_path)
#         )
#     except Exception as e:
#         logger.exception(f"PDF generation failed for investigation {investigation_id}")
#         return JSONResponse(
#             status_code=500,
#             content={"success": False, "error": "Report generation failed"}
#         )

# @router.get("/csv/{investigation_id}")
# async def export_csv(investigation_id: str):
#     """
#     Generates and downloads a forensic CSV report.
#     Catches errors to prevent crash.
#     """
#     try:
#         with get_db() as db:
#             csv_path = ReportService.export_report(investigation_id, "csv", db)
            
#         if not os.path.exists(csv_path):
#             raise FileNotFoundError("CSV file was not written successfully")
            
#         return FileResponse(
#             path=csv_path,
#             media_type="text/csv",
#             filename=os.path.basename(csv_path)
#         )
#     except Exception as e:
#         logger.exception(f"CSV generation failed for investigation {investigation_id}")
#         return JSONResponse(
#             status_code=500,
#             content={"success": False, "error": "Report generation failed"}
#         )

# @router.get("/stats")
# async def get_report_stats():
#     """
#     Returns aggregate stats on generated reports.
#     """
#     try:
#         from database.models.exported_report import ExportedReport
#         from datetime import datetime, time
        
#         with get_db() as db:
#             total = db.query(ExportedReport).count()
#             pdf_count = db.query(ExportedReport).filter(ExportedReport.report_type == "pdf").count()
#             csv_count = db.query(ExportedReport).filter(ExportedReport.report_type == "csv").count()
            
#             # Today's start in UTC
#             today_start = datetime.combine(datetime.utcnow().date(), time.min)
#             today_count = db.query(ExportedReport).filter(ExportedReport.created_at >= today_start).count()
            
#             return {
#                 "total_reports": total,
#                 "pdf_reports": pdf_count,
#                 "csv_reports": csv_count,
#                 "reports_today": today_count
#             }
#     except Exception as e:
#         logger.error(f"Error fetching report stats: {e}")
#         raise HTTPException(status_code=500, detail=str(e))

# @router.get("")
# async def get_exported_reports():
#     """
#     Returns history of generated reports.
#     """
#     try:
#         from database.models.exported_report import ExportedReport
#         from database.models.investigation import Investigation
#         with get_db() as db:
#             results = db.query(ExportedReport, Investigation.platform).\
#                 outerjoin(Investigation, ExportedReport.investigation_id == Investigation.id).\
#                 order_by(ExportedReport.created_at.desc()).all()
            
#             reports_list = []
#             for report, platform in results:
#                 d = report.to_dict()
#                 d["platform"] = platform or "twitter"
#                 reports_list.append(d)
#             return reports_list
#     except Exception as e:
#         logger.error(f"Error fetching report history: {e}")
#         raise HTTPException(status_code=500, detail=str(e))
