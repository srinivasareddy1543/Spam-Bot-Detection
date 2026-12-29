from fastapi import APIRouter
from api.schemas.responses import HealthResponse

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def get_health():
    return {
        "status": "online",
        "version": "1.0.0",
        "gpu_available": False,
        "models_loaded": True
    }
