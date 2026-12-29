from fastapi import APIRouter
import os
import json

router = APIRouter()

@router.get("/explain/global")
async def get_global_explanation():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(base_dir, 'experiments', 'xai_reports', 'feature_importance.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {"global_importance": []}
