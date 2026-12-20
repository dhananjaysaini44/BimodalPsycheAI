from __future__ import annotations

import math
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _validate_finite(value: float, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be a finite number")
    return float(value)


class ModelAnalysisResult(BaseModel):
    """
    Strict 4-field contract matching backend's MlAnalysisClient.ModelAnalysisResult
    (Jackson fail-on-unknown-properties=true).
    """

    model_config = ConfigDict(extra="forbid")

    score: float
    probability: float = Field(..., ge=0.0, le=1.0)
    severity: Literal["LOW", "MODERATE", "HIGH"]
    explanation: Optional[str] = None

    @field_validator("score", "probability")
    @classmethod
    def check_finite(cls, v: float, info) -> float:
        return _validate_finite(v, info.field_name)


class BackendFusionRequest(BaseModel):
    """
    Request payload sent by backend's MlAnalysisClient.fuse() to POST /fusion/.
    """

    model_config = ConfigDict(extra="forbid")

    text_score: float
    text_probability: float = Field(..., ge=0.0, le=1.0)
    voice_score: float
    voice_probability: float = Field(..., ge=0.0, le=1.0)

    @field_validator("text_score", "text_probability", "voice_score", "voice_probability")
    @classmethod
    def check_finite(cls, v: float, info) -> float:
        return _validate_finite(v, info.field_name)


class MultimodalFusionResponse(BaseModel):
    """
    Rich Priority 4 response schema for POST /fusion/multimodal.
    """

    score: float = Field(..., ge=0.0, le=24.0)
    probability: float = Field(..., ge=0.0, le=1.0)
    severity: Literal["LOW", "MODERATE", "HIGH"]
    explanation: str
    raw_score: float
    display_score: float = Field(..., ge=0.0, le=24.0)
    binary_flag: bool
    model_variant: str
    modality_used: str
    quality_status: str
    unimodal_breakdown: Dict[str, Any]
    participant_id: Optional[str] = None
    response_id: Optional[str] = None
    disclaimer: str
    crisis_detected: Optional[bool] = None
    crisis_screening_performed: Optional[bool] = None

    @field_validator("score", "probability", "raw_score", "display_score")
    @classmethod
    def check_finite(cls, v: float, info) -> float:
        return _validate_finite(v, info.field_name)
