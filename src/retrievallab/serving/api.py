"""FastAPI application exposing recommendations and a small demo page."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

from .service import RecommenderService

STATIC = Path(__file__).parent / "static"
_SERVICE: RecommenderService | None = None


def get_service() -> RecommenderService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = RecommenderService()
    return _SERVICE


def create_app(service: RecommenderService | None = None) -> FastAPI:
    app = FastAPI(title="retrieval-lab", version="0.1.0")

    def svc() -> RecommenderService:
        return service or get_service()

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health() -> dict:
        return svc().health()

    @app.get("/users")
    def users(limit: int = Query(50, ge=1, le=500)) -> list[dict]:
        return svc().users(limit)

    @app.get("/recommend/{user_idx}")
    def recommend(user_idx: int, k: int = Query(10, ge=1, le=50)) -> dict:
        try:
            items = svc().recommend(user_idx, k)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"user_index": user_idx, "items": items, "latency_ms": svc().last_latency_ms}

    @app.get("/retrieve/{user_idx}")
    def retrieve(user_idx: int, k: int = Query(10, ge=1, le=50)) -> dict:
        try:
            items = svc().retrieve(user_idx, k)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"user_index": user_idx, "items": items, "latency_ms": svc().last_latency_ms}

    return app


app = create_app()
