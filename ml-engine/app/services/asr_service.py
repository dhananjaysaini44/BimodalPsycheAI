"""
Faster-Whisper CPU (int8) ASR Service for BimodalPsycheAI.

Matches verified Phase 21/22 inference parameters:
- Model: Systran/faster-whisper-small.en
- Device: cpu, compute_type="int8", cpu_threads=6
- Decoding: language="en", beam_size=5, vad_filter=True, condition_on_previous_text=False
- Privacy: Never logs raw participant transcripts.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import List

import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

ASR_MODEL_ID = "Systran/faster-whisper-small.en"
DEFAULT_DEVICE = "cpu"
DEFAULT_COMPUTE_TYPE = "int8"
DEFAULT_CPU_THREADS = 6
TARGET_SR = 16000
SILENCE_RMS_THRESHOLD = 1e-6

# Known Whisper silence/end-of-stream boilerplate hallucinations.
_EXACT_HALLUCINATIONS = frozenset({
    "thank you for watching",
    "thanks for watching",
    "thank you for watching this video",
    "thanks for watching this video",
    "please subscribe",
    "like and subscribe",
    "please like and subscribe",
    "dont forget to subscribe",
    "do not forget to subscribe",
    "subscribe to my channel",
    "see you in the next video",
    "thank you for listening",
    "thanks for listening",
    "bye bye",
    "the end",
})

_PREFIX_HALLUCINATIONS = (
    "subtitles by",
    "transcribed by",
    "captioned by",
    "subtitles made by",
)

_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")


@dataclass
class ASRResult:
    """Result of Faster-Whisper transcription on a 16 kHz mono waveform."""

    transcript: str
    quality_status: str  # "ok", "silent_audio", "hallucination_filtered"
    hallucination_filtered: bool
    rms: float
    duration_sec: float
    elapsed_sec: float
    segment_count: int


def load_asr_model(
    model_id: str = ASR_MODEL_ID,
    device: str = DEFAULT_DEVICE,
    compute_type: str = DEFAULT_COMPUTE_TYPE,
    cpu_threads: int = DEFAULT_CPU_THREADS,
) -> WhisperModel:
    """Load Faster-Whisper model configured for CPU int8 inference."""
    logger.info(
        "Loading ASR model=%s device=%s compute_type=%s cpu_threads=%d",
        model_id,
        device,
        compute_type,
        cpu_threads,
    )
    return WhisperModel(
        model_id,
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
    )


def _normalize_for_hallucination_check(text: str) -> str:
    cleaned = _PUNCT_RE.sub("", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def _is_boilerplate_hallucination(text: str) -> bool:
    norm = _normalize_for_hallucination_check(text)
    if not norm:
        return False
    if norm in _EXACT_HALLUCINATIONS:
        return True
    return any(norm.startswith(prefix) for prefix in _PREFIX_HALLUCINATIONS)


def transcribe_waveform_16k(
    model: WhisperModel,
    audio_16k: np.ndarray,
) -> ASRResult:
    """
    Transcribe a 16 kHz mono float32 waveform using a preloaded WhisperModel.

    Handles empty/silent audio safely and filters known Whisper silence
    hallucination boilerplate without logging raw transcript text.
    """
    t0 = time.perf_counter()

    arr = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if arr.size > 0 and not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    duration_sec = float(arr.size / float(TARGET_SR))
    rms = float(np.sqrt(np.mean(arr ** 2))) if arr.size > 0 else 0.0

    if arr.size == 0 or rms < SILENCE_RMS_THRESHOLD:
        elapsed = time.perf_counter() - t0
        logger.info(
            "ASR skipped silent/empty audio: duration_sec=%.3f rms=%.2e elapsed_sec=%.3f",
            duration_sec,
            rms,
            elapsed,
        )
        return ASRResult(
            transcript="",
            quality_status="silent_audio",
            hallucination_filtered=False,
            rms=rms,
            duration_sec=duration_sec,
            elapsed_sec=elapsed,
            segment_count=0,
        )

    segments, _info = model.transcribe(
        arr,
        language="en",
        beam_size=5,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    kept_parts: List[str] = []
    hallucination_filtered = False
    raw_segment_count = 0

    for seg in segments:
        seg_text = (seg.text or "").strip()
        if not seg_text:
            continue
        raw_segment_count += 1
        if _is_boilerplate_hallucination(seg_text):
            hallucination_filtered = True
            continue
        kept_parts.append(seg_text)

    transcript = " ".join(kept_parts).strip()
    if transcript and _is_boilerplate_hallucination(transcript):
        transcript = ""
        hallucination_filtered = True

    if not transcript and hallucination_filtered:
        quality_status = "hallucination_filtered"
    elif not transcript:
        quality_status = "silent_audio"
    else:
        quality_status = "ok"

    elapsed = time.perf_counter() - t0
    logger.info(
        "ASR completed: status=%s hallucination_filtered=%s segments=%d/%d duration_sec=%.3f elapsed_sec=%.3f",
        quality_status,
        hallucination_filtered,
        len(kept_parts),
        raw_segment_count,
        duration_sec,
        elapsed,
    )

    return ASRResult(
        transcript=transcript,
        quality_status=quality_status,
        hallucination_filtered=hallucination_filtered,
        rms=rms,
        duration_sec=duration_sec,
        elapsed_sec=elapsed,
        segment_count=len(kept_parts),
    )
