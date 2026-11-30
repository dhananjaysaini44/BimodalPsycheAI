"""
Phase 22 Stage 3 (Orchestrator Sequential): Full Development Split (N=56) ASR Transcription.

Uses the selected winning Faster-Whisper configuration from Stage 2 (asr_config.json)
to transcribe strictly participant-only speech for all 56 Dev participants.
Official Test split (N=56) is strictly excluded.
Saves ml-training/dataset/asr_eval_v1/dev_asr_transcripts.csv.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from faster_whisper import WhisperModel

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from asr_eval_v1.asr_transcriber import (
    compute_wer_cer,
    load_and_slice_participant_audio,
    transcribe_audio_segment,
)
from asr_eval_v1.run_asr_sample_benchmark import check_hallucination_flags
from core.config import DATA_DIR, DATASET_DIR, OUTPUTS_DIR, TARGET_CLASSIFICATION, TARGET_REGRESSION
from data.split_loader import load_official_splits

REPORTS_DIR = OUTPUTS_DIR / "asr_eval_v1" / "reports"
OUT_DS_DIR = DATASET_DIR / "asr_eval_v1"
OUT_DS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    cfg = json.loads((REPORTS_DIR / "asr_config.json").read_text(encoding="utf-8"))
    model_name = str(cfg["selected_model"])
    cpu_threads = int(cfg["cpu_threads"])

    splits = load_official_splits()
    dev_pids = sorted(list(splits.dev_pids))
    test_set = set(splits.test_pids)
    train_set = set(splits.train_pids)
    labels = splits.labels_df

    assert len(dev_pids) == 56
    assert set(dev_pids).isdisjoint(test_set)
    assert set(dev_pids).isdisjoint(train_set)

    print(f"Loading winning ASR model [{model_name}] (CPU int8, threads={cpu_threads})...", flush=True)
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=cpu_threads)

    rows = []
    t_start = time.perf_counter()
    for idx, pid in enumerate(dev_pids, start=1):
        wav_path = DATA_DIR / f"{pid}_P" / f"{pid}_AUDIO.wav"
        tr_path = DATA_DIR / f"{pid}_P" / f"{pid}_Transcript.csv"

        sres = load_and_slice_participant_audio(pid, wav_path, tr_path)
        hyp_text, elapsed, rss_mb = transcribe_audio_segment(model, sres.audio, vad_filter=True)
        wer_info = compute_wer_cer(sres.reference_text, hyp_text)
        rtf = elapsed / max(sres.sliced_duration_sec, 1e-6)
        h_flags = check_hallucination_flags(hyp_text, wer_info["ref_words"], wer_info["hyp_words"])

        rows.append({
            "Participant_ID": int(pid),
            "split": "dev",
            TARGET_CLASSIFICATION: int(labels.loc[pid, TARGET_CLASSIFICATION]),
            TARGET_REGRESSION: float(labels.loc[pid, TARGET_REGRESSION]),
            "wav_duration_sec": round(sres.wav_duration_sec, 3),
            "sliced_duration_sec": round(sres.sliced_duration_sec, 3),
            "transcribe_sec": round(elapsed, 3),
            "rtf": round(rtf, 4),
            "wer": round(wer_info["wer"], 6),
            "cer": round(wer_info["cer"], 6),
            "ref_words": wer_info["ref_words"],
            "hyp_words": wer_info["hyp_words"],
            "rss_mb": round(rss_mb, 1),
            "hallucination_flags": h_flags,
            "reference_text": sres.reference_text,
            "asr_text": hyp_text,
        })
        if idx % 10 == 0 or idx == len(dev_pids):
            print(f"  Progress: {idx}/{len(dev_pids)} Dev PIDs (elapsed={time.perf_counter()-t_start:.1f}s, last PID={pid} WER={wer_info['wer']:.4f})", flush=True)

    df_out = pd.DataFrame(rows)
    assert len(df_out) == 56
    assert set(df_out["Participant_ID"]).isdisjoint(test_set)
    out_csv = OUT_DS_DIR / "dev_asr_transcripts.csv"
    df_out.to_csv(out_csv, index=False)

    summary = {
        "model": model_name,
        "dev_count": len(df_out),
        "test_excluded": True,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "mean_wer": float(df_out["wer"].mean()),
        "median_wer": float(df_out["wer"].median()),
        "mean_cer": float(df_out["cer"].mean()),
        "median_cer": float(df_out["cer"].median()),
        "mean_rtf": float(df_out["rtf"].mean()),
        "mean_transcribe_sec": float(df_out["transcribe_sec"].mean()),
        "peak_rss_mb": float(df_out["rss_mb"].max()),
        "hallucination_flagged_count": int((df_out["hallucination_flags"] != "none").sum()),
        "empty_asr_count": int((df_out["hyp_words"] == 0).sum()),
    }
    (REPORTS_DIR / "dev_full_asr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFull Dev ASR Transcription Complete! Mean WER={summary['mean_wer']:.4f}, Mean RTF={summary['mean_rtf']:.4f}", flush=True)


if __name__ == "__main__":
    main()
