import os
from pathlib import Path

_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    try:
        from dotenv import load_dotenv
        load_dotenv(dotenv_path=_env_path, override=False)
        print(f"[env] Loaded {_env_path}")
    except ImportError:
        with open(_env_path) as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith("#") and "=" in _line:
                    _k, _, _v = _line.partition("=")
                    os.environ.setdefault(_k.strip(), _v.strip())
        print(f"[env] Loaded {_env_path} (manual parser — install python-dotenv)")
else:
    print(f"[env] WARNING: {_env_path} not found")

from fastapi import FastAPI, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
import logging
import traceback

from api.routes import predict, xai, analytics, system, live_input
from api.routes import history as history_routes
from api.routes import reports as reports_routes

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(
    title="SpamBot Hybrid AI API",
    description="Real-time detection and XAI orchestration backend.",
    version="1.0.0"
)

# CORS configuration for React frontend - MUST be first middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # Set to False when using allow_origins=["*"]
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,
)

# Add GZip middleware after CORS
app.add_middleware(GZipMiddleware, minimum_size=1000)

# ---------------------------------------------------------------------------
# Global exception handler — ensures CORS headers are present on 500 errors.
# FastAPI's CORSMiddleware does NOT inject headers on unhandled exceptions,
# so the browser reports a CORS block instead of the real error body.
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    tb = traceback.format_exc()
    logger.error(f"Unhandled exception on {request.method} {request.url}:\n{tb}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": f"{type(exc).__name__}: {str(exc)}",
            "detail": "Internal server error — check backend logs for full traceback.",
        },
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "*",
            "Access-Control-Allow-Headers": "*",
        },
    )

# ---------------------------------------------------------------------------
# HTTPException handler — ensures CORS headers are present on 4xx/5xx errors
# raised explicitly via HTTPException. FastAPI's CORSMiddleware skips these
# by default, so the browser reports a CORS block instead of the structured
# error body (error_code, detail, etc.). This matches the global Exception
# handler's CORS policy while preserving the original status code and detail.
# ---------------------------------------------------------------------------
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    detail_is_object = isinstance(exc.detail, (dict, list))
    content: dict
    if detail_is_object:
        detail_obj = exc.detail if isinstance(exc.detail, dict) else {"items": exc.detail}
        if isinstance(detail_obj, dict) and "success" not in detail_obj:
            detail_obj = {**detail_obj, "success": False}
        content = detail_obj
    else:
        content = {
            "success": False,
            "detail": exc.detail,
        }
    return JSONResponse(
        status_code=exc.status_code,
        content=content,
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "*",
            "Access-Control-Allow-Headers": "*",
        },
    )

# Include Routers
app.include_router(predict.router, prefix="/api/predict", tags=["Prediction"])
app.include_router(xai.router, prefix="/api/xai", tags=["Explainable AI"])
app.include_router(analytics.router, prefix="/api/analytics", tags=["Analytics"])
app.include_router(system.router, prefix="/api/system", tags=["System Health"])
app.include_router(live_input.router)
app.include_router(history_routes.router)
app.include_router(reports_routes.router)

@app.on_event("startup")
async def startup_event():
    logger.info("Initializing Hybrid AI Pipeline services...")
    # Initialize SQLite database (auto-creates tables if missing)
    try:
        from database.connection import initialize_database
        initialize_database()
        logger.info("SQLite database ready.")
    except Exception as e:
        logger.warning(f"DB init warning (non-fatal): {e}")
    # Initialize singleton model loaders here to prevent blocking requests
    from api.services.model_loader import ModelLoader
    ModelLoader.get_instance()
    logger.info("SpamBot API successfully started.")

@app.get("/")
def read_root():
    return {"message": "SpamBot API is online. Go to /docs for Swagger UI."}
