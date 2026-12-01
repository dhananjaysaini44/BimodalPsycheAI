"""
CPU-only Raw-Audio Validation, 124-d Feature Extraction, and Scoring Service.

Feature extraction matches `ml-training/code/raw_audio_parity_v1/extractors.py`
and `ml-training/code/data/pooling.py` verbatim:
- 39-d librosa MFCC (13 static + 13 delta + 13 delta-delta @ 100 Hz)
- 23-d openSMILE eGeMAPSv01a LowLevelDescriptors (@ 100 Hz)
- Temporal mean_std pooling (ddof=1, 0.0 std when T <= 1) -> 124-d float32 vector
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from typing import Any, Dict, Literal, Optional, Tuple

import librosa
import numpy as np
import opensmile
import soundfile as sf
from fastapi import HTTPException

logger = logging.getLogger(__name__)

QualityStatus = Literal["ok", "silent_audio", "short_audio"]
SeverityLevel = Literal["LOW", "MODERATE", "HIGH"]

TARGET_SR = 16000
STD_DDOF = 1

MFCC_CONFIG: Dict[str, Any] = {
    "target_sr": TARGET_SR,
    "resample_method": "soxr_hq",
    "n_mfcc": 13,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "window": "hann",
    "center": True,
    "htk": True,
    "n_mels": 128,
    "fmin": 0.0,
    "fmax": 8000.0,
    "delta_order_1_width": 9,
    "delta_order_2_width": 9,
}

_SMILE_INSTANCE: Optional[opensmile.Smile] = None

_DISCLAIMER = (
    "This output is a non-diagnostic screening-support estimate based on acoustic "
    "voice biomarkers and should not be used as a clinical diagnosis."
)


def get_smile_egemaps() -> opensmile.Smile:
    """Return a cached CPU-only openSMILE eGeMAPSv01a LLD extractor."""
    global _SMILE_INSTANCE
    if _SMILE_INSTANCE is None:
        _SMILE_INSTANCE = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv01a,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        )
    return _SMILE_INSTANCE


@dataclass(frozen=True)
class ValidatedAudio:
    """Normalized mono 16 kHz audio signal and quality metadata."""

    signal: np.ndarray
    sample_rate: int
    duration_sec: float
    rms: float
    quality_status: QualityStatus
    orig_sr: int
    downmixed: bool
    resampled: bool


@dataclass(frozen=True)
class AudioExtractionResult:
    """124-d pooled acoustic features and quality metadata."""

    features: np.ndarray          # (124,) float32
    mfcc_pooled: np.ndarray       # (78,) float32
    egemaps_pooled: np.ndarray    # (46,) float32
    duration_sec: float
    rms: float
    quality_status: QualityStatus
    mfcc_frames: int
    egemaps_frames: int


def validate_and_load_wav_bytes(data: bytes) -> ValidatedAudio:
    """Decode WAV bytes, downmix to mono, resample to 16 kHz, and assess quality."""
    if not data:
        raise HTTPException(status_code=400, detail="Invalid or corrupted audio payload")

    try:
        signal, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    except Exception as exc:
        logger.warning("Audio payload decode failed: %s", type(exc).__name__)
        raise HTTPException(status_code=400, detail="Invalid or corrupted audio payload") from exc

    signal = np.asarray(signal, dtype=np.float32)

    downmixed = False
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1, dtype=np.float32)
        downmixed = True
    elif signal.ndim > 2:
        raise HTTPException(status_code=400, detail="Invalid or corrupted audio payload")

    if int(np.sum(~np.isfinite(signal))) > 0:
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    orig_sr = int(sr)
    if orig_sr <= 0:
        raise HTTPException(status_code=400, detail="Invalid or corrupted audio payload")

    resampled = False
    if orig_sr != TARGET_SR and signal.size > 0:
        signal = librosa.resample(
            signal,
            orig_sr=orig_sr,
            target_sr=TARGET_SR,
            res_type=MFCC_CONFIG["resample_method"],
        ).astype(np.float32)
        resampled = True

    duration_sec = float(len(signal) / TARGET_SR) if signal.size > 0 else 0.0
    rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64)))) if signal.size > 0 else 0.0

    if rms < 1e-6 or duration_sec < 0.1:
        quality_status: QualityStatus = "silent_audio"
    elif duration_sec < 1.0:
        quality_status = "short_audio"
    else:
        quality_status = "ok"

    return ValidatedAudio(
        signal=signal,
        sample_rate=TARGET_SR,
        duration_sec=duration_sec,
        rms=rms,
        quality_status=quality_status,
        orig_sr=orig_sr,
        downmixed=downmixed,
        resampled=resampled,
    )


def pool_mean_std(frames: np.ndarray, ddof: int = STD_DDOF) -> np.ndarray:
    """Apply temporal mean_std pooling along axis 0 (matching data/pooling.py)."""
    if frames.ndim != 2 or frames.shape[0] == 0 or frames.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D frame matrix, got shape={frames.shape}")

    mean_val = np.mean(frames, axis=0)
    if frames.shape[0] > 1:
        std_val = np.std(frames, axis=0, ddof=ddof)
    else:
        std_val = np.zeros(frames.shape[1], dtype=frames.dtype)

    return np.concatenate([mean_val, std_val], axis=0).astype(np.float32)


def extract_librosa_mfcc_frames(signal: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Extract 39-d MFCCs (13 static + 13 delta + 13 delta-delta) at 100 Hz."""
    mfcc_static = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=MFCC_CONFIG["n_mfcc"],
        n_fft=MFCC_CONFIG["n_fft"],
        hop_length=MFCC_CONFIG["hop_length"],
        win_length=MFCC_CONFIG["win_length"],
        window=MFCC_CONFIG["window"],
        center=MFCC_CONFIG["center"],
        htk=MFCC_CONFIG["htk"],
        n_mels=MFCC_CONFIG["n_mels"],
        fmin=MFCC_CONFIG["fmin"],
        fmax=MFCC_CONFIG["fmax"],
    )
    mfcc_delta = librosa.feature.delta(
        mfcc_static, width=MFCC_CONFIG["delta_order_1_width"], order=1
    )
    mfcc_delta2 = librosa.feature.delta(
        mfcc_static, width=MFCC_CONFIG["delta_order_2_width"], order=2
    )

    frames = np.vstack([mfcc_static, mfcc_delta, mfcc_delta2]).T.astype(np.float32)
    if int(np.sum(~np.isfinite(frames))) > 0:
        frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return frames


def extract_opensmile_egemaps_frames(
    signal: np.ndarray,
    sr: int = TARGET_SR,
    smile: Optional[opensmile.Smile] = None,
) -> np.ndarray:
    """Extract 23-d eGeMAPSv01a LowLevelDescriptors at 100 Hz using openSMILE."""
    extractor = smile if smile is not None else get_smile_egemaps()
    df = extractor.process_signal(signal, sr)
    frames = df.to_numpy(dtype=np.float32)
    if int(np.sum(~np.isfinite(frames))) > 0:
        frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return frames


def extract_audio_features_from_bytes(
    data: bytes,
    smile: Optional[opensmile.Smile] = None,
) -> AudioExtractionResult:
    """Validate raw WAV bytes and extract the 124-d pooled acoustic feature vector."""
    validated = validate_and_load_wav_bytes(data)

    if validated.quality_status == "silent_audio":
        return AudioExtractionResult(
            features=np.zeros(124, dtype=np.float32),
            mfcc_pooled=np.zeros(78, dtype=np.float32),
            egemaps_pooled=np.zeros(46, dtype=np.float32),
            duration_sec=validated.duration_sec,
            rms=validated.rms,
            quality_status=validated.quality_status,
            mfcc_frames=0,
            egemaps_frames=0,
        )

    mfcc_frames = extract_librosa_mfcc_frames(validated.signal, validated.sample_rate)
    mfcc_pooled = pool_mean_std(mfcc_frames, ddof=STD_DDOF)

    eg_frames = extract_opensmile_egemaps_frames(
        validated.signal, validated.sample_rate, smile=smile
    )
    eg_pooled = pool_mean_std(eg_frames, ddof=STD_DDOF)

    combined = np.concatenate([mfcc_pooled, eg_pooled], axis=0).astype(np.float32)

    return AudioExtractionResult(
        features=combined,
        mfcc_pooled=mfcc_pooled,
        egemaps_pooled=eg_pooled,
        duration_sec=validated.duration_sec,
        rms=validated.rms,
        quality_status=validated.quality_status,
        mfcc_frames=int(mfcc_frames.shape[0]),
        egemaps_frames=int(eg_frames.shape[0]),
    )


def map_score_to_severity(display_score: float) -> SeverityLevel:
    """Map clamped PHQ-8-scale display score [0, 24] to LOW / MODERATE / HIGH."""
    if display_score < 10.0:
        return "LOW"
    if display_score < 15.0:
        return "MODERATE"
    return "HIGH"


def score_audio_features(
    extraction: AudioExtractionResult,
    cls_bundle: Dict[str, Any],
    reg_bundle: Dict[str, Any],
) -> Tuple[float, float, SeverityLevel, str]:
    """Run unimodal audio classification + regression and build the 4-field result tuple."""
    if extraction.quality_status == "silent_audio":
        explanation = (
            f"quality_status=silent_audio (duration={extraction.duration_sec:.2f}s, "
            f"rms={extraction.rms:.2e}): insufficient speech energy for acoustic analysis; "
            f"defaulting to baseline score 0.0 and probability 0.0. {_DISCLAIMER}"
        )
        return 0.0, 0.0, "LOW", explanation

    features_2d = extraction.features.reshape(1, -1)

    margin = float(cls_bundle["pipeline"].decision_function(features_2d)[0])
    probability = float(
        cls_bundle["platt"].predict_proba(np.array([[margin]], dtype=np.float64))[0, 1]
    )
    probability = float(np.clip(probability, 0.0, 1.0))
    tau = float(cls_bundle.get("tau", 0.5))

    raw_score = float(reg_bundle["pipeline"].predict(features_2d)[0])
    display_score = float(np.clip(raw_score, 0.0, 24.0))
    severity = map_score_to_severity(display_score)

    quality_note = (
        f"quality_status={extraction.quality_status} (audio shorter than 1.0s; interpret with caution)"
        if extraction.quality_status == "short_audio"
        else f"quality_status={extraction.quality_status}"
    )

    explanation = (
        f"Acoustic analysis over {extraction.duration_sec:.2f}s ({quality_note}) using 124-d "
        f"MFCC + eGeMAPS features produced display_score={display_score:.2f}/24.0 "
        f"and calibrated probability={probability:.3f} (threshold tau={tau:.3f}, severity={severity}). "
        f"{_DISCLAIMER}"
    )
    return display_score, probability, severity, explanation
