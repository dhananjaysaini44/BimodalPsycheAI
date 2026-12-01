"""FastAPI entry point for BimodalPsycheAI CPU ML Engine."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI

from app.routers import fusion, orchestrator, text_analysis, voice_analysis
from app.services.model_registry import get_model_registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = get_model_registry()
    registry.load_all()
    app.state.model_registry = registry
    yield


app = FastAPI(
    title="BimodalPsycheAI Depression Screening ML Engine",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(orchestrator.router, prefix="/orchestrator", tags=["orchestrator"])
app.include_router(text_analysis.router, prefix="/analyze/text", tags=["text"])
app.include_router(voice_analysis.router, prefix="/analyze/voice", tags=["voice"])
app.include_router(fusion.router, prefix="/fusion", tags=["fusion"])


@app.get("/health")
def health() -> Dict[str, Any]:
    registry = getattr(app.state, "model_registry", None)
    if registry is None:
        registry = get_model_registry()
    summary = registry.health_summary()
    is_ready = bool(summary.get("ready"))
    return {
        "status": "ok" if is_ready else "degraded",
        "is_ready": is_ready,
        **summary,
    }
