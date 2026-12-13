from __future__ import annotations

import io
import logging
from typing import Any, Dict, List, Literal, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch

from app.schemas.analysis import (
    BackendFusionRequest,
    ModelAnalysisResult,
    MultimodalFusionResponse,
)
from app.orchestrator.crisis_detector import check_crisis_signal
from app.services.model_registry import ModelRegistry

logger = logging.getLogger(__name__)

TARGET_SR = 16000
CHUNK_SIZE = 250
STRIDE = 190
BATCH_SIZE = 32
PHQ8_MIN = 0.0
PHQ8_MAX = 24.0

SCREENING_DISCLAIMER = (
    "Non-diagnostic screening-support estimate only. "
    "Not a clinical diagnosis or substitute for professional mental health evaluation."
)


def _clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def _score_to_severity(score: float) -> Literal["LOW", "MODERATE", "HIGH"]:
    if score >= 15.0:
        return "HIGH"
    if score >= 5.0:
        return "MODERATE"
    return "LOW"


def _pool_mean_std(frames: np.ndarray, ddof: int) -> np.ndarray:
    mean_vec = np.mean(frames, axis=0)
    if frames.shape[0] > ddof:
        std_vec = np.std(frames, axis=0, ddof=ddof)
    else:
        std_vec = np.zeros_like(mean_vec)
    vec = np.concatenate([mean_vec, std_vec], axis=0)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)


def _predict_svc_platt(bundle: Dict[str, Any], features: np.ndarray) -> float:
    margin = bundle["pipeline"].decision_function(features).reshape(-1, 1)
    return float(bundle["platt"].predict_proba(margin)[:, 1][0])


def fuse_late_scores(request: BackendFusionRequest) -> ModelAnalysisResult:
    """
    Phase 24 late_convex regression blend (0.10 * voice + 0.90 * text, clamped [0, 24])
    and probability blend (0.20 * voice + 0.80 * text, clamped [0, 1]).
    Returns strictly 4-field ModelAnalysisResult for backend MlAnalysisClient.
    """
    raw_score = 0.10 * request.voice_score + 0.90 * request.text_score
    score = _clamp(raw_score, PHQ8_MIN, PHQ8_MAX)
    probability = _clamp(
        0.20 * request.voice_probability + 0.80 * request.text_probability,
        0.0,
        1.0,
    )
    severity = _score_to_severity(score)
    explanation = (
        f"Late convex fusion (0.90 text + 0.10 voice; fused score {score:.2f}/24, "
        f"probability {probability:.2f}). {SCREENING_DISCLAIMER}"
    )
    return ModelAnalysisResult(
        score=score,
        probability=probability,
        severity=severity,
        explanation=explanation,
    )


def _decode_audio_bytes(audio_bytes: bytes) -> Tuple[Optional[np.ndarray], float, str]:
    """
    Decode raw audio bytes to 16 kHz mono float32 signal.
    Returns (signal_or_none, duration_sec, status_tag).
    """
    if not audio_bytes:
        return None, 0.0, "empty_audio_file"

    signal: Optional[np.ndarray] = None
    sr: int = TARGET_SR

    try:
        signal, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    except Exception:
        try:
            signal, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=False)
            signal = np.asarray(signal, dtype=np.float32)
        except Exception:
            return None, 0.0, "corrupted_or_unreadable_audio"

    if signal is None or signal.size == 0:
        return None, 0.0, "empty_audio_signal"

    if signal.ndim == 2:
        # soundfile returns (N, C); librosa returns (C, N)
        axis = 1 if signal.shape[0] >= signal.shape[1] else 0
        signal = np.mean(signal, axis=axis, dtype=np.float32)

    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    if int(sr) != TARGET_SR:
        signal = librosa.resample(
            signal,
            orig_sr=int(sr),
            target_sr=TARGET_SR,
            res_type="soxr_hq",
        ).astype(np.float32)

    duration_sec = float(len(signal) / TARGET_SR)
    rms = float(np.sqrt(np.mean(np.square(signal)))) if len(signal) > 0 else 0.0
    peak = float(np.max(np.abs(signal))) if len(signal) > 0 else 0.0

    if duration_sec < 0.1 or rms < 1e-6 or peak < 1e-6:
        return None, duration_sec, "silent_or_too_short_audio"

    quality = "short_audio" if duration_sec < 2.0 else "ok"
    return signal, duration_sec, quality


def _extract_audio_124(signal: np.ndarray, smile: Any) -> np.ndarray:
    """
    Extracts 124-d combined audio features (78-d librosa MFCC mean_std ddof=1 +
    46-d openSMILE eGeMAPSv01a LLD mean_std ddof=1).
    """
    mfcc_static = librosa.feature.mfcc(
        y=signal,
        sr=TARGET_SR,
        n_mfcc=13,
        n_fft=512,
        hop_length=160,
        win_length=400,
        window="hann",
        center=True,
        htk=True,
        n_mels=128,
        fmin=0.0,
        fmax=8000.0,
    )
    n_frames = mfcc_static.shape[1]
    delta_width = 9 if n_frames >= 9 else max(3, n_frames if n_frames % 2 == 1 else n_frames - 1)
    if n_frames >= 3:
        mfcc_delta = librosa.feature.delta(mfcc_static, width=delta_width, order=1)
        mfcc_delta2 = librosa.feature.delta(mfcc_static, width=delta_width, order=2)
    else:
        mfcc_delta = np.zeros_like(mfcc_static)
        mfcc_delta2 = np.zeros_like(mfcc_static)

    mfcc_frames = np.vstack([mfcc_static, mfcc_delta, mfcc_delta2]).T.astype(np.float32)
    mfcc_frames = np.nan_to_num(mfcc_frames, nan=0.0, posinf=0.0, neginf=0.0)
    mfcc_pooled = _pool_mean_std(mfcc_frames, ddof=1)

    eg_df = smile.process_signal(signal, TARGET_SR)
    eg_frames = np.nan_to_num(eg_df.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    eg_pooled = _pool_mean_std(eg_frames, ddof=1)

    return np.concatenate([mfcc_pooled, eg_pooled], axis=0).reshape(1, 124)


def _transcribe_audio(whisper_model: Any, signal: np.ndarray) -> str:
    segments, _ = whisper_model.transcribe(
        signal,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    parts = [seg.text.strip() for seg in segments if getattr(seg, "text", None) and seg.text.strip()]
    return " ".join(parts).strip()


def _chunk_and_encode_text(
    text: str,
    tokenizer: Any,
    bert_model: Any,
    device: str,
) -> Optional[np.ndarray]:
    """
    Tokenizes and chunks text (W=250, S=190) and returns (K, 768) attention-masked
    mean-pooled DistilBERT embeddings, or None if text has 0 tokens.
    """
    cleaned = text.strip()
    if not cleaned:
        return None

    tokens = tokenizer.encode(cleaned, add_special_tokens=False)
    n_tokens = len(tokens)
    if n_tokens == 0:
        return None

    if n_tokens <= CHUNK_SIZE:
        slices = [(0, n_tokens)]
    else:
        slices = []
        for start in range(0, n_tokens, STRIDE):
            end = min(start + CHUNK_SIZE, n_tokens)
            slices.append((start, end))
            if end == n_tokens:
                break

    chunk_texts = [
        tokenizer.decode(tokens[s:e], skip_special_tokens=True)
        for s, e in slices
    ]

    all_embeds: List[np.ndarray] = []
    bert_model.eval()
    for i in range(0, len(chunk_texts), BATCH_SIZE):
        batch = chunk_texts[i : i + BATCH_SIZE]
        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = bert_model(**inputs)
            hidden = outputs.last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
            summed = torch.sum(hidden * mask, dim=1)
            counts = torch.clamp(mask.sum(dim=1), min=1e-9)
            pooled = (summed / counts).cpu().numpy().astype(np.float32)
            all_embeds.append(pooled)

    return np.vstack(all_embeds)


def _pool_text_embeddings(embeds: np.ndarray) -> Dict[str, Any]:
    k_chunks = embeds.shape[0]
    whole_median = np.median(embeds, axis=0).astype(np.float64).reshape(1, 768)
    whole_mean_std = _pool_mean_std(embeds, ddof=0).reshape(1, 1536)

    concat_mean: Optional[np.ndarray] = None
    if k_chunks >= 3:
        early_idx = [i for i in range(k_chunks) if i < k_chunks / 3.0]
        mid_idx = [i for i in range(k_chunks) if k_chunks / 3.0 <= i < 2.0 * k_chunks / 3.0]
        late_idx = [i for i in range(k_chunks) if i >= 2.0 * k_chunks / 3.0]
        early_m = np.mean(embeds[early_idx], axis=0)
        mid_m = np.mean(embeds[mid_idx], axis=0)
        late_m = np.mean(embeds[late_idx], axis=0)
        concat_mean = np.concatenate([early_m, mid_m, late_m], axis=0).astype(np.float64).reshape(1, 2304)

    return {
        "k_chunks": k_chunks,
        "whole_median": whole_median,
        "whole_mean_std": whole_mean_std,
        "concat_mean": concat_mean,
    }


def run_multimodal_fusion(
    registry: ModelRegistry,
    audio_bytes: Optional[bytes] = None,
    text: Optional[str] = None,
    typed_response: bool = False,
    participant_id: Optional[str] = None,
    response_id: Optional[str] = None,
    use_late_fallback: bool = False,
    include_crisis_signal: bool = False,
) -> MultimodalFusionResponse:
    """
    Executes Priority 4 multimodal inference with dynamic K-chunk classification routing,
    early/late regression, and graceful unimodal fallbacks.
    """
    audio_features: Optional[np.ndarray] = None
    audio_duration: float = 0.0
    audio_quality: str = "not_provided"
    signal: Optional[np.ndarray] = None

    if audio_bytes is not None and not typed_response:
        signal, audio_duration, audio_quality = _decode_audio_bytes(audio_bytes)
        if signal is not None:
            audio_features = _extract_audio_124(signal, registry.smile)
    elif typed_response:
        audio_quality = "typed_response_skipped"

    transcript_source = "none"
    effective_text = text.strip() if text and text.strip() else ""
    asr_transcript = ""
    if effective_text:
        transcript_source = "provided_text"
    elif signal is not None:
        asr_transcript = _transcribe_audio(registry.whisper_model, signal)
        effective_text = asr_transcript
        transcript_source = "asr" if effective_text else "asr_empty"

    text_pooled: Optional[Dict[str, Any]] = None
    if effective_text:
        embeds = _chunk_and_encode_text(
            effective_text,
            registry.tokenizer,
            registry.bert_model,
            registry.bert_device,
        )
        if embeds is not None and embeds.shape[0] >= 1:
            text_pooled = _pool_text_embeddings(embeds)

    audio_available = audio_features is not None
    text_available = text_pooled is not None

    if not audio_available and not text_available:
        raise ValueError("No valid speech or text content could be extracted for analysis.")

    # Compute unimodal breakdown (without logging raw inputs)
    unimodal_breakdown: Dict[str, Any] = {
        "audio": {"available": False, "quality": audio_quality, "duration_sec": round(audio_duration, 3)},
        "text": {"available": False, "chunks": 0, "source": transcript_source},
    }

    if audio_available:
        au_reg_bundle = registry.get_bundle("unimodal_audio_combined_ridge_reg")
        au_cls_bundle = registry.get_bundle("unimodal_audio_combined_124_cls")
        au_raw = float(au_reg_bundle["pipeline"].predict(audio_features)[0])
        au_prob = _clamp(_predict_svc_platt(au_cls_bundle, audio_features), 0.0, 1.0)
        au_tau = registry.get_threshold("unimodal_audio_combined_124_cls")
        unimodal_breakdown["audio"] = {
            "available": True,
            "raw_score": round(au_raw, 4),
            "display_score": round(_clamp(au_raw, PHQ8_MIN, PHQ8_MAX), 4),
            "probability": round(au_prob, 4),
            "binary_flag": bool(au_prob >= au_tau),
            "quality": audio_quality,
            "duration_sec": round(audio_duration, 3),
        }

    if text_available:
        tx_reg_bundle = registry.get_bundle("unimodal_text_whole_mean_std_ridge_reg")
        tx_cls_bundle = registry.get_bundle("unimodal_text_whole_median_cls")
        tx_raw = float(tx_reg_bundle["pipeline"].predict(text_pooled["whole_mean_std"])[0])
        tx_prob = _clamp(_predict_svc_platt(tx_cls_bundle, text_pooled["whole_median"]), 0.0, 1.0)
        tx_tau = registry.get_threshold("unimodal_text_whole_median_cls")
        unimodal_breakdown["text"] = {
            "available": True,
            "raw_score": round(tx_raw, 4),
            "display_score": round(_clamp(tx_raw, PHQ8_MIN, PHQ8_MAX), 4),
            "probability": round(tx_prob, 4),
            "binary_flag": bool(tx_prob >= tx_tau),
            "chunks": int(text_pooled["k_chunks"]),
            "source": transcript_source,
        }

    # Route multimodal vs unimodal fallback
    if audio_available and text_available:
        modality_used = "multimodal"
        quality_status = audio_quality
        k_chunks = int(text_pooled["k_chunks"])

        if k_chunks >= 3 and text_pooled["concat_mean"] is not None:
            cls_key = "early_logreg__concat_mean"
            x_cls = np.hstack([audio_features, text_pooled["concat_mean"]])
        else:
            cls_key = "early_logreg__whole_median"
            x_cls = np.hstack([audio_features, text_pooled["whole_median"]])

        cls_bundle = registry.get_bundle(cls_key)
        probability = _clamp(float(cls_bundle["pipeline"].predict_proba(x_cls)[:, 1][0]), 0.0, 1.0)
        tau = registry.get_threshold(cls_key)
        binary_flag = bool(probability >= tau)

        if use_late_fallback:
            reg_key = "late_convex__audio_combined_ridge__text_whole_mean_std_ridge"
            late_bundle = registry.get_bundle(reg_key)
            w_a = float(late_bundle["w_audio"])
            w_t = float(late_bundle["w_text"])
            pred_a = float(late_bundle["audio_pipeline"].predict(audio_features)[0])
            pred_t = float(late_bundle["text_pipeline"].predict(text_pooled["whole_mean_std"])[0])
            raw_score = w_a * pred_a + w_t * pred_t
        else:
            reg_key = "early_ridge__audio_combined_124__whole_mean_std"
            reg_bundle = registry.get_bundle(reg_key)
            x_reg = np.hstack([audio_features, text_pooled["whole_mean_std"]])
            raw_score = float(reg_bundle["pipeline"].predict(x_reg)[0])

        model_variant = f"{cls_key} + {reg_key}"
        explanation = (
            f"Multimodal fusion ({cls_key}, K={k_chunks} chunks; {reg_key}). "
            f"Quality status: {quality_status}. {SCREENING_DISCLAIMER}"
        )

    elif text_available:
        modality_used = "text_only_typed_response" if typed_response else "text_only"
        if typed_response:
            quality_status = "typed_response_text_only"
        elif audio_bytes is not None:
            quality_status = f"{audio_quality}_fallback_text_only"
        else:
            quality_status = "text_only_input"

        raw_score = float(unimodal_breakdown["text"]["raw_score"])
        probability = float(unimodal_breakdown["text"]["probability"])
        binary_flag = bool(unimodal_breakdown["text"]["binary_flag"])
        model_variant = "unimodal_text_whole_median_cls + unimodal_text_whole_mean_std_ridge_reg"
        explanation = (
            f"Text-only fallback ({quality_status}, K={text_pooled['k_chunks']} chunks; "
            f"no fabricated audio features used). {SCREENING_DISCLAIMER}"
        )

    else:
        # Audio-only fallback (empty ASR and no text provided)
        modality_used = "audio_only"
        quality_status = "empty_asr_low_confidence_audio_regression"
        raw_score = float(unimodal_breakdown["audio"]["raw_score"])
        probability = float(unimodal_breakdown["audio"]["probability"])
        binary_flag = bool(unimodal_breakdown["audio"]["binary_flag"])
        model_variant = "unimodal_audio_combined_124_cls + unimodal_audio_combined_ridge_reg"
        explanation = (
            "LOW-CONFIDENCE WARNING: ASR produced an empty transcript and no text was provided; "
            "falling back to audio-only models (unimodal audio regression has substantially lower "
            f"accuracy than multimodal/text). {SCREENING_DISCLAIMER}"
        )

    display_score = _clamp(raw_score, PHQ8_MIN, PHQ8_MAX)
    severity = _score_to_severity(display_score)
    response_fields = {
        "score": display_score,
        "probability": probability,
        "severity": severity,
        "explanation": explanation,
        "raw_score": float(raw_score),
        "display_score": display_score,
        "binary_flag": binary_flag,
        "model_variant": model_variant,
        "modality_used": modality_used,
        "quality_status": quality_status,
        "unimodal_breakdown": unimodal_breakdown,
        "participant_id": participant_id,
        "response_id": response_id,
        "disclaimer": SCREENING_DISCLAIMER,
    }
    if include_crisis_signal:
        response_fields["crisis_detected"] = (
            check_crisis_signal(asr_transcript) if asr_transcript else False
        )
        response_fields["crisis_screening_performed"] = bool(asr_transcript)

    logger.info(
        "Multimodal fusion completed: modality=%s quality=%s variant=%s",
        modality_used,
        quality_status,
        model_variant,
    )

    return MultimodalFusionResponse(**response_fields)
