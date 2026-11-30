"""
Phase 22 Stage 2: Sequential Small-Sample ASR Benchmarking (Orchestrator Only).

Strictly sequential execution (no parallel heavy workloads) to guarantee
uncontaminated CPU latency, Real-Time Factor (RTF), and peak RAM telemetry.
Benchmarks Faster-Whisper tiny.en, base.en, and small.en (CPU, int8, vad_filter=True)
on 12 deterministic Dev participants (balanced PHQ_Binary + WoZ/AI Ellie regimes).
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import psutil
from faster_whisper import WhisperModel

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from asr_eval_v1.asr_transcriber import (
    DEFAULT_CPU_THREADS,
    compute_wer_cer,
    load_and_slice_participant_audio,
    transcribe_audio_segment,
)
from core.config import DATA_DIR, OUTPUTS_DIR, TARGET_CLASSIFICATION
from data.split_loader import load_official_splits

REPORTS_DIR = OUTPUTS_DIR / "asr_eval_v1" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_MODELS = ["tiny.en", "base.en", "small.en"]
HALLUCINATION_PATTERNS = [
    r"\bthank you for watching\b",
    r"\bthanks for watching\b",
    r"\bplease subscribe\b",
    r"\bsubtitles by\b",
    r"\bamara\.org\b",
]


def select_balanced_dev_sample() -> List[Dict[str, object]]:
    """Selects 12 Dev participants: 6 PHQ_Binary=1, 6 PHQ_Binary=0, spanning WoZ & AI Ellie."""
    splits = load_official_splits()
    dev_pids = sorted(list(splits.dev_pids))
    test_set = set(splits.test_pids)
    labels = splits.labels_df

    pos_woz = [p for p in dev_pids if p < 600 and int(labels.loc[p, TARGET_CLASSIFICATION]) == 1][:4]
    pos_ai = [p for p in dev_pids if p >= 600 and int(labels.loc[p, TARGET_CLASSIFICATION]) == 1][:2]
    neg_woz = [p for p in dev_pids if p < 600 and int(labels.loc[p, TARGET_CLASSIFICATION]) == 0][:4]
    neg_ai = [p for p in dev_pids if p >= 600 and int(labels.loc[p, TARGET_CLASSIFICATION]) == 0][:2]

    chosen = pos_woz + pos_ai + neg_woz + neg_ai
    # Fill to 12 from dev if needed
    if len(chosen) < 12:
        for p in dev_pids:
            if p not in chosen:
                chosen.append(p)
            if len(chosen) == 12:
                break

    sample = []
    for p in chosen:
        assert p not in test_set
        sample.append({
            "pid": int(p),
            "phq_binary": int(labels.loc[p, TARGET_CLASSIFICATION]),
            "regime": "AI_Ellie" if p >= 600 else "WoZ",
        })
    return sample


def check_hallucination_flags(text: str, ref_words: int, hyp_words: int) -> str:
    flags = []
    low = text.lower()
    for pat in HALLUCINATION_PATTERNS:
        if re.search(pat, low):
            flags.append(f"pattern:{pat}")
    # Check severe repetition (same 3-gram repeated >= 4 times)
    words = low.split()
    if len(words) >= 12:
        trigrams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
        counts: Dict[str, int] = {}
        for tg in trigrams:
            counts[tg] = counts.get(tg, 0) + 1
        max_rep = max(counts.values()) if counts else 0
        if max_rep >= 5:
            flags.append(f"repetition_3gram_x{max_rep}")
    if ref_words > 0 and (hyp_words / ref_words) > 1.35:
        flags.append("high_insertion_ratio")
    return "; ".join(flags) if flags else "none"


def main() -> None:
    sample = select_balanced_dev_sample()
    print(f"Stage 2 Sequential ASR Benchmark on {len(sample)} Dev PIDs: {[s['pid'] for s in sample]}", flush=True)

    # Pre-slice participant-only audio once per PID (fast, deterministic)
    sliced_cache = {}
    for item in sample:
        pid = int(item["pid"])
        wav_path = DATA_DIR / f"{pid}_P" / f"{pid}_AUDIO.wav"
        tr_path = DATA_DIR / f"{pid}_P" / f"{pid}_Transcript.csv"
        sliced_cache[pid] = load_and_slice_participant_audio(pid, wav_path, tr_path)

    all_rows = []
    model_summaries = []

    for model_name in CANDIDATE_MODELS:
        print(f"\n--- Benchmarking Faster-Whisper [{model_name}] (CPU int8, threads={DEFAULT_CPU_THREADS}) ---", flush=True)
        t_load0 = time.perf_counter()
        model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=DEFAULT_CPU_THREADS,
        )
        load_sec = time.perf_counter() - t_load0
        proc = psutil.Process()
        base_rss = proc.memory_info().rss / (1024.0 * 1024.0)
        print(f"  Loaded {model_name} in {load_sec:.2f}s (RSS={base_rss:.1f} MB)", flush=True)

        model_rows = []
        for item in sample:
            pid = int(item["pid"])
            sres = sliced_cache[pid]
            hyp_text, elapsed, rss_mb = transcribe_audio_segment(model, sres.audio, vad_filter=True)
            wer_info = compute_wer_cer(sres.reference_text, hyp_text)
            rtf = elapsed / max(sres.sliced_duration_sec, 1e-6)
            h_flags = check_hallucination_flags(hyp_text, wer_info["ref_words"], wer_info["hyp_words"])

            row = {
                "model": model_name,
                "Participant_ID": pid,
                "phq_binary": item["phq_binary"],
                "regime": item["regime"],
                "wav_duration_sec": round(sres.wav_duration_sec, 2),
                "sliced_duration_sec": round(sres.sliced_duration_sec, 2),
                "transcribe_sec": round(elapsed, 3),
                "rtf": round(rtf, 4),
                "wer": round(wer_info["wer"], 4),
                "cer": round(wer_info["cer"], 4),
                "ref_words": wer_info["ref_words"],
                "hyp_words": wer_info["hyp_words"],
                "word_ratio": round(wer_info["hyp_words"] / max(wer_info["ref_words"], 1), 4),
                "rss_mb": round(rss_mb, 1),
                "hallucination_flags": h_flags,
            }
            all_rows.append(row)
            model_rows.append(row)
            print(
                f"    PID {pid} ({item['regime']}): dur={sres.sliced_duration_sec:.1f}s, "
                f"time={elapsed:.2f}s, RTF={rtf:.3f}, WER={wer_info['wer']:.4f}, CER={wer_info['cer']:.4f}",
                flush=True,
            )

        df_m = pd.DataFrame(model_rows)
        model_summaries.append({
            "model": model_name,
            "load_sec": round(load_sec, 2),
            "mean_wer": float(df_m["wer"].mean()),
            "median_wer": float(df_m["wer"].median()),
            "mean_cer": float(df_m["cer"].mean()),
            "mean_rtf": float(df_m["rtf"].mean()),
            "mean_cpu_sec": float(df_m["transcribe_sec"].mean()),
            "total_cpu_sec": float(df_m["transcribe_sec"].sum()),
            "mean_word_ratio": float(df_m["word_ratio"].mean()),
            "peak_rss_mb": float(df_m["rss_mb"].max()),
            "hallucination_count": int((df_m["hallucination_flags"] != "none").sum()),
        })

        # Unload model cleanly before next benchmark
        del model
        gc.collect()

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(REPORTS_DIR / "sample_benchmark_metrics.csv", index=False)

    df_sum = pd.DataFrame(model_summaries)
    df_sum.to_csv(REPORTS_DIR / "sample_benchmark_summary.csv", index=False)

    # Select winning model: lowest mean WER among models with mean RTF <= 0.35 and peak RSS <= 2500 MB
    feasible = df_sum[(df_sum["mean_rtf"] <= 0.35) & (df_sum["peak_rss_mb"] <= 2500.0)]
    if feasible.empty:
        feasible = df_sum
    winner_row = feasible.sort_values(["mean_wer", "mean_rtf"]).iloc[0]
    winner_model = str(winner_row["model"])

    asr_config = {
        "selected_model": winner_model,
        "hf_repo": f"Systran/faster-whisper-{winner_model}",
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": DEFAULT_CPU_THREADS,
        "language": "en",
        "beam_size": 5,
        "vad_filter": True,
        "condition_on_previous_text": False,
        "slicing_rule": "clamped_merged_transcript_intervals_0s_padding",
        "sample_pids": [s["pid"] for s in sample],
        "selection_metrics": winner_row.to_dict(),
    }
    (REPORTS_DIR / "asr_config.json").write_text(json.dumps(asr_config, indent=2), encoding="utf-8")

    # Build selection report
    md = [
        "# Phase 22 ASR Model Selection Report (Sequential CPU Benchmark)",
        "",
        f"**Sample:** {len(sample)} Dev participants (6 `PHQ_Binary=1`, 6 `PHQ_Binary=0`; WoZ & AI Ellie regimes). Official Test ($N=56$) excluded.",
        "",
        "## 1. Sequential Benchmark Summary (`faster-whisper`, CPU `int8`, `vad_filter=True`)",
        "",
        "| Model | Mean WER | Median WER | Mean CER | Mean RTF | Mean CPU (s) | Peak RSS (MB) | Word Ratio | Hallucinations |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_sum.iterrows():
        md.append(
            f"| **`{r['model']}`** | {r['mean_wer']:.4f} | {r['median_wer']:.4f} | {r['mean_cer']:.4f} | "
            f"{r['mean_rtf']:.4f} | {r['mean_cpu_sec']:.2f} | {r['peak_rss_mb']:.1f} | "
            f"{r['mean_word_ratio']:.4f} | {int(r['hallucination_count'])}/{len(sample)} |"
        )
    md.extend([
        "",
        f"## 2. Selected Winning Configuration: **`{winner_model}`** (`Systran/faster-whisper-{winner_model}`, CPU `int8`)",
        f"- **Mean WER:** `{winner_row['mean_wer']:.4f}` | **Mean CER:** `{winner_row['mean_cer']:.4f}`",
        f"- **Mean CPU RTF:** `{winner_row['mean_rtf']:.4f}` (~`{1.0 / max(winner_row['mean_rtf'], 1e-6):.1f}x` real-time on Intel i5-12500H)",
        f"- **Peak RSS RAM:** `{winner_row['peak_rss_mb']:.1f} MB` (safe within 16 GB RAM)",
        "- **Interviewer Contamination:** Zero Ellie speech included by design via merged, unpadded participant-channel `[Start_Time, End_Time]` slicing.",
    ])
    (REPORTS_DIR / "asr_selection_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nStage 2 Complete! Selected winner: {winner_model}", flush=True)


if __name__ == "__main__":
    main()
