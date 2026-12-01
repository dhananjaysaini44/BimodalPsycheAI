"""
Text Analysis Router (`POST /analyze/text/`).

Returns strictly the 4-field ModelAnalysisResult JSON:
  {score, probability, severity, explanation}
with zero extra top-level keys (required by backend fail-on-unknown-properties=true).
Never logs raw participant transcripts.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Literal, Tuple

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from app.services.text_service import (
    extract_participant_text,
    extract_text_features,
    load_text_encoder,
)

logger = logging.getLogger(__name__)

router = APIRouter()

_NON_DIAGNOSTIC_DISCLAIMER = (
    "This automated screening-support output is not a clinical diagnosis."
)


class TextAnalysisRequest(BaseModel):
    """Input payload for unimodal text screening analysis."""

    model_config = ConfigDict(extra="ignore")

    text: str = ""
    typed_response: bool = False


class ModelAnalysisResult(BaseModel):
    """Strict 4-field response contract expected by the backend."""

    model_config = ConfigDict(extra="forbid")

    score: float
    probability: float
    severity: Literal["LOW", "MODERATE", "HIGH"]
    explanation: str


def _get_from_registry(registry: Any, *keys: str) -> Any:
    if registry is None:
        return None
    bundles = getattr(registry, "bundles", None)
    for key in keys:
        if isinstance(bundles, Mapping) and key in bundles:
            return bundles[key]
        if isinstance(registry, Mapping) and key in registry:
            return registry[key]
        if hasattr(registry, key):
            return getattr(registry, key)
    return None


@lru_cache(maxsize=1)
def _get_fallback_text_encoder() -> Tuple[Any, Any]:
    return load_text_encoder(device="cpu")


def _compute_severity(score: float) -> Literal["LOW", "MODERATE", "HIGH"]:
    if score < 10.0:
        return "LOW"
    if score < 15.0:
        return "MODERATE"
    return "HIGH"


@router.post("/", response_model=ModelAnalysisResult)
def analyze_text(payload: TextAnalysisRequest, request: Request) -> ModelAnalysisResult:
    """Analyze participant-only text using frozen DistilBERT + linear screening heads."""
    registry = getattr(request.app.state, "model_registry", None)

    cls_artifact = _get_from_registry(
        registry,
        "unimodal_text_whole_median_cls",
        "unimodal_text_whole_median_cls.joblib",
    )
    reg_artifact = _get_from_registry(
        registry,
        "unimodal_text_whole_mean_std_ridge_reg",
        "unimodal_text_whole_mean_std_ridge_reg.joblib",
    )

    if cls_artifact is None or reg_artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Text analysis models are not loaded in app.state.model_registry.",
        )

    participant_text = extract_participant_text(payload)
    if not participant_text:
        typed_tag = " [typed_response]" if payload.typed_response else ""
        logger.info(
            "Text analysis completed: status=empty_text typed_response=%s",
            payload.typed_response,
        )
        return ModelAnalysisResult(
            score=0.0,
            probability=0.0,
            severity="LOW",
            explanation=(
                f"No participant text was available for linguistic screening analysis.{typed_tag} "
                f"{_NON_DIAGNOSTIC_DISCLAIMER}"
            ),
        )

    tokenizer = _get_from_registry(registry, "tokenizer", "text_tokenizer", "distilbert_tokenizer")
    encoder = _get_from_registry(
        registry, "bert_model", "text_encoder", "distilbert_model", "distilbert_encoder"
    )
    if tokenizer is None or encoder is None:
        tokenizer, encoder = _get_fallback_text_encoder()

    features = extract_text_features(
        tokenizer=tokenizer,
        model=encoder,
        text=participant_text,
        device="cpu",
    )

    if features.quality_status == "empty_text" or features.whole_median is None or features.whole_mean_std is None:
        typed_tag = " [typed_response]" if payload.typed_response else ""
        return ModelAnalysisResult(
            score=0.0,
            probability=0.0,
            severity="LOW",
            explanation=(
                f"No tokenizable participant text was available for linguistic screening analysis.{typed_tag} "
                f"{_NON_DIAGNOSTIC_DISCLAIMER}"
            ),
        )

    x_median = features.whole_median.reshape(1, -1)
    x_mean_std = features.whole_mean_std.reshape(1, -1)

    decision_score = cls_artifact["pipeline"].decision_function(x_median)
    probability = float(
        np.clip(
            cls_artifact["platt"].predict_proba(decision_score.reshape(-1, 1))[:, 1][0],
            0.0,
            1.0,
        )
    )

    raw_score = float(reg_artifact["pipeline"].predict(x_mean_std)[0])
    display_score = float(np.clip(raw_score, 0.0, 24.0))
    severity = _compute_severity(display_score)

    typed_tag = " [typed_response]" if payload.typed_response else ""
    explanation = (
        f"Unimodal text screening estimate: score {display_score:.2f}/24 ({severity}), "
        f"risk probability {probability:.2f} across {features.num_chunks} chunk(s).{typed_tag} "
        f"{_NON_DIAGNOSTIC_DISCLAIMER}"
    )

    logger.info(
        "Text analysis completed: status=ok chunks=%d severity=%s score=%.2f prob=%.4f typed_response=%s",
        features.num_chunks,
        severity,
        display_score,
        probability,
        payload.typed_response,
    )

    return ModelAnalysisResult(
        score=round(display_score, 4),
        probability=round(probability, 4),
        severity=severity,
        explanation=explanation,
    )
