"""Voice analysis router exposing POST /analyze/voice/."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple

import joblib
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict

from app.services.audio_service import (
    extract_audio_features_from_bytes,
    score_audio_features,
)

logger = logging.getLogger(__name__)

router = APIRouter()

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
_FALLBACK_CACHE: Dict[str, Any] = {}


class ModelAnalysisResult(BaseModel):
    """Strict 4-field response schema matching backend MlAnalysisClient.ModelAnalysisResult."""

    model_config = ConfigDict(extra="forbid")

    score: float
    probability: float
    severity: Literal["LOW", "MODERATE", "HIGH"]
    explanation: str


def _resolve_audio_models(
    request: Request,
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Any]]:
    """Resolve audio classifier, regressor, and optional openSMILE instance from app state."""
    registry = getattr(request.app.state, "model_registry", None)
    cls_bundle: Optional[Dict[str, Any]] = None
    reg_bundle: Optional[Dict[str, Any]] = None
    smile: Optional[Any] = None

    if registry is not None:
        if isinstance(registry, dict):
            cls_bundle = registry.get("audio_cls") or registry.get("unimodal_audio_combined_124_cls")
            reg_bundle = registry.get("audio_reg") or registry.get("unimodal_audio_combined_ridge_reg")
            smile = registry.get("smile") or registry.get("opensmile_egemaps")
        else:
            cls_bundle = getattr(registry, "audio_cls", None) or getattr(
                registry, "unimodal_audio_combined_124_cls", None
            )
            reg_bundle = getattr(registry, "audio_reg", None) or getattr(
                registry, "unimodal_audio_combined_ridge_reg", None
            )
            smile = getattr(registry, "smile", None) or getattr(
                registry, "opensmile_egemaps", None
            )

    if cls_bundle is None or reg_bundle is None:
        cls_path = _MODELS_DIR / "unimodal_audio_combined_124_cls.joblib"
        reg_path = _MODELS_DIR / "unimodal_audio_combined_ridge_reg.joblib"
        if not cls_path.exists() or not reg_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Audio analysis models are not loaded",
            )
        if "cls" not in _FALLBACK_CACHE:
            _FALLBACK_CACHE["cls"] = joblib.load(cls_path)
        if "reg" not in _FALLBACK_CACHE:
            _FALLBACK_CACHE["reg"] = joblib.load(reg_path)
        cls_bundle = _FALLBACK_CACHE["cls"]
        reg_bundle = _FALLBACK_CACHE["reg"]

    return cls_bundle, reg_bundle, smile


@router.post("/", response_model=ModelAnalysisResult)
async def analyze_voice(
    request: Request,
    file: UploadFile = File(...),
) -> ModelAnalysisResult:
    """Analyze an uploaded WAV recording and return the 4-field ModelAnalysisResult."""
    data = await file.read()
    cls_bundle, reg_bundle, smile = _resolve_audio_models(request)

    extraction = extract_audio_features_from_bytes(data, smile=smile)
    display_score, probability, severity, explanation = score_audio_features(
        extraction, cls_bundle, reg_bundle
    )

    return ModelAnalysisResult(
        score=display_score,
        probability=probability,
        severity=severity,
        explanation=explanation,
    )
