# """
# History API routes — expose SQLite investigation history to frontend.
# """
# from fastapi import APIRouter, Query, HTTPException
# from typing import Optional

# router = APIRouter(prefix="/api/history", tags=["Investigation History"])


# @router.get("/")
# def get_history(
#     limit: int = Query(default=20, ge=1, le=100),
#     offset: int = Query(default=0, ge=0),
#     prediction: Optional[str] = Query(default=None),
#     search: Optional[str] = Query(default=None),
#     sort_by: str = Query(default="created_at"),
#     sort_dir: str = Query(default="desc"),
# ):
#     """Returns paginated investigation history with optional filters."""
#     try:
#         from database.connection import get_db
#         from database.repositories.investigation_repository import get_investigations
#         with get_db() as db:
#             return get_investigations(
#                 db,
#                 limit=limit,
#                 offset=offset,
#                 prediction_filter=prediction,
#                 search=search,
#                 sort_by=sort_by,
#                 sort_dir=sort_dir,
#             )
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"History query failed: {str(e)}")


# @router.get("/stats")
# def get_stats():
#     """Returns aggregate stats for the analytics dashboard."""
#     try:
#         from database.connection import get_db
#         from database.repositories.investigation_repository import get_history_stats
#         with get_db() as db:
#             return get_history_stats(db)
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=f"Stats query failed: {str(e)}")


# @router.get("/{investigation_id}")
# def get_investigation(investigation_id: str):
#     """Returns full detail for a single investigation."""
#     try:
#         from database.connection import get_db
#         from database.repositories.investigation_repository import get_investigation_by_id
#         with get_db() as db:
#             result = get_investigation_by_id(db, investigation_id)
#         if not result:
#             raise HTTPException(status_code=404, detail="Investigation not found")
#         return result
#     except HTTPException:
#         raise
#     except Exception as e:
#         raise HTTPException(status_code=500, detail=str(e))
