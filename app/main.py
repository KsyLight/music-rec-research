from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from app.service import RecommendationService
from src.llm_client import verify_admin_token

app = FastAPI(
    title="Music RecSys LLM Research Service",
    version="1.0.0",
    description="Web service for comparing classical and LLM-based music recommendation methods with Prometheus metrics.",
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_service: Optional[RecommendationService] = None


def get_service() -> RecommendationService:
    global _service
    if _service is None:
        _service = RecommendationService()
    return _service


class RecommendRequest(BaseModel):
    method: str = Field(..., description="One of: popularity, cf_ease, metadata_tfidf, metadata_llm_features, llm_direct, llm_agent")
    user_id: Optional[str] = Field(default=None, description="Catalog user_id from test_pools")
    custom_track_ids: Optional[List[int]] = Field(default=None, description="List of track_idx values for custom history")
    top_k: int = Field(default=10, ge=1, le=30)
    model: Optional[str] = Field(default=None, description="Optional override for OpenAI-compatible model name")
    llm_api_key: Optional[str] = Field(default=None, description="Optional session-only API key (never persisted)")
    llm_base_url: Optional[str] = Field(default=None, description="Optional session-only OpenAI-compatible base URL")
    llm_folder_id: Optional[str] = Field(default=None, description="Optional session-only Yandex Cloud folder ID")
    admin_provider_id: Optional[str] = Field(default=None, description="Optional admin-only server LLM provider preset ID")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    svc = get_service()
    return {
        "status": "ok",
        "catalog_tracks": len(svc.catalog),
        "llm_configured": svc.llm_config.is_configured,
        "llm_model": svc.llm_config.model,
        "llm_base_url": svc.llm_config.base_url,
        "has_llm_features": svc.has_llm_features,
    }


@app.get("/api/config")
def api_config() -> dict:
    svc = get_service()
    return {
        "methods": svc.METHODS,
        "llm_configured": svc.llm_config.is_configured,
        "default_model": svc.llm_config.model,
        "base_url": svc.llm_config.base_url,
        "has_llm_features": svc.has_llm_features,
    }


@app.get("/api/profiles")
def api_profiles(limit: int = Query(default=30, ge=1, le=150)) -> dict:
    svc = get_service()
    return {"profiles": svc.list_profiles(limit=limit)}


@app.get("/api/tracks")
def api_tracks(q: str = Query(default=""), limit: int = Query(default=15, ge=1, le=50)) -> dict:
    svc = get_service()
    return {"tracks": svc.search_tracks(q, limit=limit)}


@app.get("/api/admin/providers")
def api_admin_providers(x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token")) -> dict:
    if not verify_admin_token(x_admin_token):
        raise HTTPException(status_code=403, detail="Неверный или отсутствующий токен администратора")
    svc = get_service()
    return {"providers": svc.list_admin_providers()}


@app.post("/api/recommend")
def api_recommend(
    req: RecommendRequest,
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
) -> dict:
    svc = get_service()
    if req.admin_provider_id and not verify_admin_token(x_admin_token):
        raise HTTPException(status_code=403, detail="Доступ к серверным API-пресетам разрешен только администратору")
    try:
        return svc.recommend(
            method=req.method,
            user_id=req.user_id,
            custom_track_ids=req.custom_track_ids,
            top_k=req.top_k,
            model=req.model,
            llm_api_key=req.llm_api_key,
            llm_base_url=req.llm_base_url,
            llm_folder_id=req.llm_folder_id,
            admin_provider_id=req.admin_provider_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
