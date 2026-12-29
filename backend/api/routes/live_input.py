# from fastapi import APIRouter, HTTPException
# from pydantic import BaseModel
# from live_pipeline.parsers import parse_social_input

# router = APIRouter(prefix="/api/live", tags=["Live Profile Input"])

# class ParseRequest(BaseModel):
#     input_text: str

# @router.post("/parse")
# async def parse_input(request: ParseRequest):
#     """
#     Parses and normalizes a live profile input (URL or handle).
#     Delegates to backend/live_pipeline/parsers.
#     """
#     result = parse_social_input(request.input_text)
    
#     if not result.get("success"):
#         # We return a 400 with the structured error to display on frontend
#         raise HTTPException(status_code=400, detail=result.get("error"))
        
#     return result

# @router.post("/validate")
# async def validate_input(request: ParseRequest):
#     """
#     Quick validation check without throwing HTTP exceptions.
#     Used for frontend live typing validation.
#     """
#     return parse_social_input(request.input_text)

# @router.post("/fetch")
# async def fetch_profile_data(request: ParseRequest):
#     """
#     Executes the Phase B data extraction pipeline with Cache & Fallback checks.
#     """
#     # 1. Parse Input
#     parse_res = parse_social_input(request.input_text)
#     if not parse_res.get("success"):
#         raise HTTPException(status_code=400, detail=parse_res.get("error"))
        
#     username = parse_res["username"]
#     platform = parse_res["platform"]
#     cache_key = f"{platform}_{username}"
    
#     # 2. Check Cache
#     from live_pipeline.cache.live_cache import profile_cache
#     cached = profile_cache.get(cache_key)
#     if cached:
#         # Inject cache flag
#         cached["source"] = "live_cache"
#         return cached
        
#     # 3. Trigger Extraction Pipeline
#     # PHASE D.7: Handle RuntimeError when all providers fail (DemoProvider disabled)
#     from live_pipeline.providers import fetch_live_profile
#     try:
#         data = await fetch_live_profile(platform, username)
#     except RuntimeError as e:
#         raise HTTPException(
#             status_code=502,
#             detail={
#                 "error": "all_providers_failed",
#                 "message": str(e),
#             },
#         )
#     except Exception as e:
#         raise HTTPException(
#             status_code=502,
#             detail={
#                 "error": "provider_fetch_failed",
#                 "message": str(e),
#             },
#         )
    
#     # 4. Save to Cache
#     profile_cache.set(cache_key, data)
    
#     return data


# @router.get("/test/twitter/{username}")
# async def test_twitterapi_profile(username: str):
#     """
#     Debug endpoint for the raw TwitterAPI.io profile fetch.
#     """
#     from live_pipeline.providers.twitterapi_provider import TwitterAPIProvider

#     provider = TwitterAPIProvider()
#     try:
#         return await provider.fetch_profile(username)
#     except Exception as exc:
#         raise HTTPException(
#             status_code=502,
#             detail={
#                 "error": "twitterapi_io_fetch_failed",
#                 "message": str(exc),
#             },
#         )

# class AnalyzeRequest(BaseModel):
#     input: str

# @router.post("/analyze")
# async def analyze_live_profile(request: AnalyzeRequest):
#     """
#     Phase D: Full live inference pipeline.
#     URL/handle → Provider → Feature Engineering → Validation → CatBoost → XAI → Response.

#     PHASE D.7.4: Instagram strict mode — returns 503 when provider is unavailable.
#     """
#     from api.services.live_inference_service import run_live_inference
#     result = await run_live_inference(request.input)

#     if not result.get("success"):
#         # inference_blocked = provider failed (no demo fallback) → 503 Service Unavailable
#         # other errors (parse, validation) → 400 Bad Request
#         status_code = 503 if result.get("inference_blocked") else 400
#         raise HTTPException(
#             status_code=status_code,
#             detail={
#                 "success": False,
#                 "error": result.get("error", "Inference failed"),
#                 "error_code": result.get("error_code", ""),
#                 "detail": result.get("detail", ""),
#                 "platform": result.get("platform", ""),
#                 "username": result.get("username", ""),
#                 "profile_source": result.get("profile_source", ""),
#                 "posts_source": result.get("posts_source", ""),
#                 "inference_blocked": result.get("inference_blocked", False),
#                 "reason": result.get("reason", ""),
#                 "developer_detail": result.get("developer_detail", ""),
#             },
#         )

#     return result 
