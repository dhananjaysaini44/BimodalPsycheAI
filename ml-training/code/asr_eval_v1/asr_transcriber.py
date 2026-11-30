"""
Participant-Only Audio Slicing & Faster-Whisper CPU (int8) Transcriber.

Implements the verified Stage 1 slicing rule:
1. Load WAV via soundfile (native 16 kHz preserved without resampling; 48 kHz stereo downmixed & resampled).
2. Clamp [Start_Time, End_Time] from {pid}_Transcript.csv to [0.0, T_wav], discard e <= s.
3. Merge overlapping/adjacent intervals (0.0 s padding) to prevent audio duplication & Ellie contamination.
4. Transcribe strictly on CPU using Faster-Whisper (int8, vad_filter=True, condition_on_previous_text=False).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jiwer
import librosa
import numpy as np
import pandas as pd
import psutil
import soundfile as sf
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

TARGET_SR = 16000
DEFAULT_CPU_THREADS = 6

WER_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemovePunctuation(),
    jiwer.RemoveMultipleSpaces(),
    jiwer.Strip(),
])


@dataclass
class SlicedAudioResult:
    """Participant-only sliced waveform and metadata."""
    participant_id: int
    audio: np.ndarray                 # 1D float32 mono at 16 kHz
    orig_sr: int
    orig_channels: int
    wav_duration_sec: float
    sliced_duration_sec: float
    num_raw_intervals: int
    num_merged_intervals: int
    reference_text: str
    resampled: bool
    downmixed: bool


def merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Sorts and merges overlapping or adjacent [start, end] intervals."""
    if not intervals:
        return []
    sorted_ivs = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged: List[Tuple[float, float]] = [sorted_ivs[0]]
    for s, e in sorted_ivs[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def load_and_slice_participant_audio(
    pid: int,
    wav_path: Path,
    transcript_csv_path: Path,
) -> SlicedAudioResult:
    """
    Loads {pid}_AUDIO.wav and extracts strictly participant-only speech
    segments defined by merged, clamped [Start_Time, End_Time] intervals.
    """
    if not wav_path.exists():
        raise FileNotFoundError(f"Missing WAV: {wav_path}")
    if not transcript_csv_path.exists():
        raise FileNotFoundError(f"Missing Transcript CSV: {transcript_csv_path}")

    info = sf.info(str(wav_path))
    signal, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)

    downmixed = False
    if signal.ndim == 2:
        signal = np.mean(signal, axis=1, dtype=np.float32)
        downmixed = True

    if not np.isfinite(signal).all():
        signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    resampled = False
    if int(sr) != TARGET_SR:
        signal = librosa.resample(
            signal,
            orig_sr=int(sr),
            target_sr=TARGET_SR,
            res_type="soxr_hq",
        ).astype(np.float32)
        resampled = True

    n_samples = len(signal)
    wav_dur = n_samples / float(TARGET_SR)

    df_t = pd.read_csv(transcript_csv_path)
    raw_intervals: List[Tuple[float, float]] = []
    texts: List[str] = []

    for _, row in df_t.iterrows():
        txt = str(row.get("Text", "")).strip()
        if txt and txt.lower() != "nan":
            texts.append(txt)
        s = max(0.0, float(row["Start_Time"]))
        e = min(wav_dur, float(row["End_Time"]))
        if e > s:
            raw_intervals.append((s, e))

    merged_ivs = merge_intervals(raw_intervals)
    chunks: List[np.ndarray] = []
    for s, e in merged_ivs:
        i0 = max(0, int(round(s * TARGET_SR)))
        i1 = min(n_samples, int(round(e * TARGET_SR)))
        if i1 > i0:
            chunks.append(signal[i0:i1])

    if chunks:
        sliced_audio = np.concatenate(chunks, axis=0).astype(np.float32)
    else:
        sliced_audio = np.zeros(0, dtype=np.float32)

    return SlicedAudioResult(
        participant_id=pid,
        audio=sliced_audio,
        orig_sr=int(sr),
        orig_channels=int(info.channels),
        wav_duration_sec=float(wav_dur),
        sliced_duration_sec=float(len(sliced_audio) / float(TARGET_SR)),
        num_raw_intervals=len(raw_intervals),
        num_merged_intervals=len(merged_ivs),
        reference_text=" ".join(texts),
        resampled=resampled,
        downmixed=downmixed,
    )


def compute_wer_cer(reference: str, hypothesis: str) -> Dict[str, float]:
    """Computes normalized WER and CER using jiwer."""
    ref_norm = WER_TRANSFORM(reference)
    hyp_norm = WER_TRANSFORM(hypothesis)
    if not ref_norm:
        return {"wer": 0.0 if not hyp_norm else 1.0, "cer": 0.0 if not hyp_norm else 1.0, "ref_words": 0, "hyp_words": len(hyp_norm.split())}
    if not hyp_norm:
        return {"wer": 1.0, "cer": 1.0, "ref_words": len(ref_norm.split()), "hyp_words": 0}
    return {
        "wer": float(jiwer.wer(ref_norm, hyp_norm)),
        "cer": float(jiwer.cer(ref_norm, hyp_norm)),
        "ref_words": len(ref_norm.split()),
        "hyp_words": len(hyp_norm.split()),
    }


def transcribe_audio_segment(
    model: WhisperModel,
    audio_16k: np.ndarray,
    vad_filter: bool = True,
) -> Tuple[str, float, float]:
    """
    Transcribes a 16 kHz mono float32 waveform using an already-loaded WhisperModel.
    Handles empty or silent audio safely.
    Returns (transcript_text, elapsed_sec, rss_mb).
    """
    proc = psutil.Process()
    t0 = time.perf_counter()

    if audio_16k.size == 0 or float(np.sqrt(np.mean(audio_16k ** 2))) < 1e-6:
        return "", time.perf_counter() - t0, proc.memory_info().rss / (1024.0 * 1024.0)

    segments, _info = model.transcribe(
        audio_16k,
        language="en",
        beam_size=5,
        vad_filter=vad_filter,
        condition_on_previous_text=False,
    )
    text_parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
    transcript = " ".join(text_parts)
    elapsed = time.perf_counter() - t0
    rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    return transcript, elapsed, rss_mb
