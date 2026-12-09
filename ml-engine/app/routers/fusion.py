from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.schemas.analysis import (
    BackendFusionRequest,
    ModelAnalysisResult,
    MultimodalFusionResponse,
)
from app.services.fusion_service import fuse_late_scores, run_multimodal_fusion
from app.services.model_registry import get_model_registry

router = APIRouter()


@router.post("/", response_model=ModelAnalysisResult)
def fuse_scores(request: BackendFusionRequest) -> ModelAnalysisResult:
    """
    Backend MlAnalysisClient.fuse() contract: accepts unimodal text and voice
    scores/probabilities and returns strictly 4-field ModelAnalysisResult.
    """
    return fuse_late_scores(request)


@router.post(
    "/multimodal",
    response_model=MultimodalFusionResponse,
    response_model_exclude_unset=True,
)
async def fuse_multimodal(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    typed_response: bool = Form(False),
    participant_id: Optional[str] = Form(None),
    response_id: Optional[str] = Form(None),
    expected_participant_id: Optional[str] = Form(None),
    expected_response_id: Optional[str] = Form(None),
    use_late_fallback: bool = Form(False),
    include_crisis_signal: bool = Form(False),
    prompt: Optional[str] = Form(None),
    phq8_answers: Optional[str] = Form(None),
) -> MultimodalFusionResponse:
    """
    Priority 4 multimodal fusion endpoint with dynamic K-chunk classification routing,
    early/late regression, and graceful unimodal fallbacks.
    """
    if (prompt is not None and prompt.strip()) or (phq8_answers is not None and phq8_answers.strip()):
        raise HTTPException(
            status_code=422,
            detail="Prompt text and PHQ-8 answers are strictly isolated and must not be submitted for ML inference.",
        )

    if expected_participant_id is not None and expected_participant_id != participant_id:
        raise HTTPException(
            status_code=422,
            detail="participant_id does not match expected_participant_id.",
        )

    if expected_response_id is not None and expected_response_id != response_id:
        raise HTTPException(
            status_code=422,
            detail="response_id does not match expected_response_id.",
        )

    has_text = bool(text and text.strip())
    if file is None and not has_text:
        raise HTTPException(
            status_code=422,
            detail="Either an audio file or non-empty text must be provided.",
        )

    registry = get_model_registry()
    if not registry.is_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "message": "ML models are not ready",
                "missing_artifacts": registry.missing_artifacts,
            },
        )

    audio_bytes: Optional[bytes] = None
    if file is not None:
        audio_bytes = await file.read()
        if not audio_bytes and not has_text:
            raise HTTPException(
                status_code=422,
                detail="Uploaded audio file is empty and no fallback text was provided.",
            )

    try:
        return run_multimodal_fusion(
            registry=registry,
            audio_bytes=audio_bytes,
            text=text,
            typed_response=typed_response,
            participant_id=participant_id,
            response_id=response_id,
            use_late_fallback=use_late_fallback,
            include_crisis_signal=include_crisis_signal,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
