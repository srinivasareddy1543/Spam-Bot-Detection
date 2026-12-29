from fastapi import APIRouter

router = APIRouter()

@router.get("/overview")
async def get_overview():
    return {
        "total_analyzed": 14285,
        "bots_detected": 3842,
        "avg_confidence": 0.954,
        "active_clusters": 12
    }
