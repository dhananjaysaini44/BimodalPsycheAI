"""
Raw-Audio Feature Extractors for Phase 21 (Roadmap Phase B).

Implements CPU-compatible, deterministic extractors from raw .wav recordings:
- MFCC (39-d at 100 Hz: 13 static + 13 delta + 13 delta-delta) via librosa
- eGeMAPS (23-d at 100 Hz: eGeMAPSv01a LowLevelDescriptors) via opensmile
- Temporal mean_std pooling (ddof=1) via existing ml-training/code/data/pooling.py
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
import opensmile
import psutil
import soundfile as sf

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data.pooling import STD_DDOF, get_pooled_feature_names, pool_sequence

logger = logging.getLogger(__name__)

TARGET_SR = 16000
MFCC_CONFIG: Dict[str, Any] = {
    "library": "librosa",
    "target_sr": TARGET_SR,
    "mono_downmix": "mean_channels",
    "resample_method": "soxr_hq",
    "peak_normalize": False,
    "n_mfcc": 13,
    "n_fft": 512,
    "win_length": 400,       # 25 ms at 16 kHz
    "hop_length": 160,       # 10 ms at 16 kHz -> 100 Hz frame rate
    "window": "hann",
    "center": True,
    "htk": True,
    "n_mels": 128,
    "fmin": 0.0,
    "fmax": 8000.0,
    "delta_order_1_width": 9,
    "delta_order_2_width": 9,
    "pooling_strategy": "mean_std",
    "pooling_ddof": STD_DDOF,
}

EGEMAPS_CONFIG: Dict[str, Any] = {
    "library": "opensmile",
    "target_sr": TARGET_SR,
    "mono_downmix": "mean_channels",
    "resample_method": "soxr_hq",
    "feature_set": "eGeMAPSv01a",
    "feature_level": "LowLevelDescriptors",
    "expected_dim": 23,
    "frame_rate_hz": 100.0,
    "pooling_strategy": "mean_std",
    "pooling_ddof": STD_DDOF,
}

MFCC_BASE_NAMES: List[str] = (
    [f"librosa_mfcc[{i}]" for i in range(13)]
    + [f"librosa_mfcc_de[{i}]" for i in range(13)]
    + [f"librosa_mfcc_de_de[{i}]" for i in range(13)]
)

_SMILE_INSTANCE: Optional[opensmile.Smile] = None


def get_smile_egemaps() -> opensmile.Smile:
    """Returns a cached opensmile eGeMAPSv01a LLD extractor."""
    global _SMILE_INSTANCE
    if _SMILE_INSTANCE is None:
        _SMILE_INSTANCE = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv01a,
            feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
        )
    return _SMILE_INSTANCE


@dataclass
class AudioLoadInfo:
    """Metadata recorded while loading and normalizing a raw WAV file."""
    orig_sr: int
    orig_channels: int
    subtype: str
    duration_sec: float
    resampled: bool
    downmixed: bool
    non_finite_replaced: int


def load_audio_mono_16k(wav_path: Path) -> Tuple[np.ndarray, int, AudioLoadInfo]:
    """
    Loads a WAV file using soundfile, converts to mono (if multi-channel),
    resamples to 16,000 Hz (if needed), and checks finiteness.
    """
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    info = sf.info(str(wav_path))
    signal, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)

    downmixed = False
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1, dtype=np.float32)
        downmixed = True

    non_finite_count = int(np.sum(~np.isfinite(signal)))
    if non_finite_count > 0:
        logger.warning(f"Replaced {non_finite_count} non-finite audio samples in {wav_path.name}")
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    resampled = False
    if int(sr) != TARGET_SR:
        signal = librosa.resample(
            signal,
            orig_sr=int(sr),
            target_sr=TARGET_SR,
            res_type=MFCC_CONFIG["resample_method"],
        ).astype(np.float32)
        resampled = True

    load_info = AudioLoadInfo(
        orig_sr=int(sr),
        orig_channels=int(info.channels),
        subtype=str(info.subtype),
        duration_sec=float(len(signal) / TARGET_SR),
        resampled=resampled,
        downmixed=downmixed,
        non_finite_replaced=non_finite_count,
    )
    return signal, TARGET_SR, load_info


def extract_librosa_mfcc_frames(signal: np.ndarray, sr: int = TARGET_SR) -> Tuple[np.ndarray, List[str], int]:
    """
    Extracts 39-d MFCCs (13 static + 13 delta + 13 delta-delta) at 100 Hz.
    Returns (frames [T, 39], feature_names, non_finite_replaced).
    """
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
    mfcc_delta = librosa.feature.delta(mfcc_static, width=MFCC_CONFIG["delta_order_1_width"], order=1)
    mfcc_delta2 = librosa.feature.delta(mfcc_static, width=MFCC_CONFIG["delta_order_2_width"], order=2)

    frames = np.vstack([mfcc_static, mfcc_delta, mfcc_delta2]).T.astype(np.float32)
    non_finite = int(np.sum(~np.isfinite(frames)))
    if non_finite > 0:
        frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return frames, list(MFCC_BASE_NAMES), non_finite


def extract_opensmile_egemaps_frames(signal: np.ndarray, sr: int = TARGET_SR) -> Tuple[np.ndarray, List[str], int]:
    """
    Extracts 23-d eGeMAPSv01a LowLevelDescriptors at 100 Hz using opensmile.
    Returns (frames [T, 23], feature_names, non_finite_replaced).
    """
    smile = get_smile_egemaps()
    df = smile.process_signal(signal, sr)
    feature_names = list(df.columns)
    frames = df.to_numpy(dtype=np.float32)
    non_finite = int(np.sum(~np.isfinite(frames)))
    if non_finite > 0:
        frames = np.nan_to_num(frames, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return frames, feature_names, non_finite


@dataclass
class ParticipantRawExtraction:
    """Pooled raw-audio features and runtime telemetry for one participant."""
    participant_id: int
    mfcc_pooled: np.ndarray          # (78,)
    egemaps_pooled: np.ndarray       # (46,)
    combined_pooled: np.ndarray      # (124,)
    mfcc_feature_names: List[str]
    egemaps_feature_names: List[str]
    mfcc_frames: int
    egemaps_frames: int
    duration_sec: float
    load_time_sec: float
    mfcc_time_sec: float
    egemaps_time_sec: float
    total_time_sec: float
    rss_mb: float
    warnings: List[str]


def extract_participant_pooled(pid: int, wav_path: Path) -> ParticipantRawExtraction:
    """Runs end-to-end raw WAV loading, MFCC & eGeMAPS extraction, and mean_std pooling."""
    proc = psutil.Process()
    warnings: List[str] = []

    t0 = time.perf_counter()
    signal, sr, load_info = load_audio_mono_16k(wav_path)
    t_load = time.perf_counter() - t0
    if load_info.downmixed:
        warnings.append(f"Downmixed {load_info.orig_channels}ch -> mono")
    if load_info.resampled:
        warnings.append(f"Resampled {load_info.orig_sr} Hz -> {TARGET_SR} Hz")
    if load_info.non_finite_replaced > 0:
        warnings.append(f"Replaced {load_info.non_finite_replaced} non-finite audio samples")

    t1 = time.perf_counter()
    mfcc_frames, mfcc_base_names, mfcc_nf = extract_librosa_mfcc_frames(signal, sr)
    mfcc_pooled = pool_sequence(mfcc_frames, "mean_std", ddof=STD_DDOF).astype(np.float32)
    t_mfcc = time.perf_counter() - t1
    if mfcc_nf > 0:
        warnings.append(f"Replaced {mfcc_nf} non-finite MFCC values")

    t2 = time.perf_counter()
    eg_frames, eg_base_names, eg_nf = extract_opensmile_egemaps_frames(signal, sr)
    eg_pooled = pool_sequence(eg_frames, "mean_std", ddof=STD_DDOF).astype(np.float32)
    t_eg = time.perf_counter() - t2
    if eg_nf > 0:
        warnings.append(f"Replaced {eg_nf} non-finite eGeMAPS values")

    combined = np.concatenate([mfcc_pooled, eg_pooled], axis=0).astype(np.float32)
    total_time = time.perf_counter() - t0
    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)

    return ParticipantRawExtraction(
        participant_id=pid,
        mfcc_pooled=mfcc_pooled,
        egemaps_pooled=eg_pooled,
        combined_pooled=combined,
        mfcc_feature_names=get_pooled_feature_names(mfcc_base_names, "mean_std"),
        egemaps_feature_names=get_pooled_feature_names(eg_base_names, "mean_std"),
        mfcc_frames=int(mfcc_frames.shape[0]),
        egemaps_frames=int(eg_frames.shape[0]),
        duration_sec=load_info.duration_sec,
        load_time_sec=t_load,
        mfcc_time_sec=t_mfcc,
        egemaps_time_sec=t_eg,
        total_time_sec=total_time,
        rss_mb=rss_mb,
        warnings=warnings,
    )
