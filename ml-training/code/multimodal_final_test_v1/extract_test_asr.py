"""
Phase 24 (Subagent 1B): Official E-DAIC Test Split (N=56) Participant-Only ASR & DistilBERT Extractor.

Reuses verbatim:
- ml-training/code/asr_eval_v1/asr_transcriber.py:
    participant-only WAV slicing, Faster-Whisper (small.en, CPU int8, vad_filter=True,
    condition_on_previous_text=False), WER/CER/RTF/RSS logging.
- ml-training/code/asr_eval_v1/evaluate_distilbert_drift.py (Phase 18B exact):
    frozen distilbert/distilbert-base-uncased, W=250, S=190, attention-mask-aware mean pooling,
    whole__median (768-d), whole__mean_std (1536-d), concat__mean (2304-d, excluding K < 3).

Outputs to ml-training/dataset/multimodal_final_test_v1/asr/ (strictly .gitignored).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from faster_whisper import WhisperModel
from transformers import AutoModel, AutoTokenizer

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from asr_eval_v1.asr_transcriber import (
    compute_wer_cer,
    load_and_slice_participant_audio,
    transcribe_audio_segment,
)
from asr_eval_v1.evaluate_distilbert_drift import (
    BATCH_SIZE,
    CHUNK_SIZE,
    MODEL_ID,
    STRIDE,
    aggregate_mean,
    aggregate_mean_std,
    aggregate_median,
    build_segment_assignments,
    chunk_transcript,
    encode_chunks_with_pooling,
    set_seed,
)
from core.config import DATA_DIR, DATASET_DIR, OUTPUTS_DIR
from data.split_loader import load_official_splits

ASR_CONFIG_PATH = OUTPUTS_DIR / "asr_eval_v1" / "reports" / "asr_config.json"
OUT_ASR_DIR = DATASET_DIR / "multimodal_final_test_v1" / "asr"


def main() -> None:
    set_seed(42)
    OUT_ASR_DIR.mkdir(parents=True, exist_ok=True)

    # Load exact Phase 22 ASR config
    cfg = json.loads(ASR_CONFIG_PATH.read_text(encoding="utf-8"))
    model_name = str(cfg["selected_model"])
    cpu_threads = int(cfg["cpu_threads"])
    vad_filter = bool(cfg.get("vad_filter", True))

    splits = load_official_splits()
    test_pids = sorted(list(splits.test_pids))
    train_set = set(splits.train_pids)
    dev_set = set(splits.dev_pids)

    assert len(test_pids) == 56, f"Expected 56 Test PIDs, got {len(test_pids)}"
    assert set(test_pids).isdisjoint(train_set), "Test/Train overlap detected!"
    assert set(test_pids).isdisjoint(dev_set), "Test/Dev overlap detected!"

    # ------------------------------------------------------------------
    # Step 1: Participant-Only Audio Slicing & Faster-Whisper CPU (int8)
    # ------------------------------------------------------------------
    print(
        f"Loading ASR model [{model_name}] (CPU int8, threads={cpu_threads}, vad_filter={vad_filter})...",
        flush=True,
    )
    model_asr = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=cpu_threads)

    asr_rows: List[Dict] = []
    t_asr_start = time.perf_counter()

    for idx, pid in enumerate(test_pids, start=1):
        wav_path = DATA_DIR / f"{pid}_P" / f"{pid}_AUDIO.wav"
        tr_path = DATA_DIR / f"{pid}_P" / f"{pid}_Transcript.csv"

        sres = load_and_slice_participant_audio(pid, wav_path, tr_path)
        hyp_text, elapsed, rss_mb = transcribe_audio_segment(
            model_asr, sres.audio, vad_filter=vad_filter
        )
        wer_info = compute_wer_cer(sres.reference_text, hyp_text)
        rtf = elapsed / max(sres.sliced_duration_sec, 1e-6)

        asr_rows.append({
            "Participant_ID": int(pid),
            "split": "test",
            "wav_duration_sec": round(sres.wav_duration_sec, 3),
            "sliced_duration_sec": round(sres.sliced_duration_sec, 3),
            "transcribe_sec": round(elapsed, 3),
            "rtf": round(rtf, 4),
            "wer": round(wer_info["wer"], 6),
            "cer": round(wer_info["cer"], 6),
            "ref_words": int(wer_info["ref_words"]),
            "hyp_words": int(wer_info["hyp_words"]),
            "rss_mb": round(rss_mb, 1),
            "ref_text": sres.reference_text,
            "asr_text": hyp_text,
        })
        if idx % 10 == 0 or idx == len(test_pids):
            print(
                f"  ASR Progress: {idx}/{len(test_pids)} "
                f"(wall={time.perf_counter() - t_asr_start:.1f}s)",
                flush=True,
            )

    total_asr_wall_sec = time.perf_counter() - t_asr_start
    del model_asr

    df_asr = pd.DataFrame(asr_rows).sort_values("Participant_ID").reset_index(drop=True)
    assert len(df_asr) == 56
    assert df_asr["asr_text"].isna().sum() == 0, "Found null asr_text!"

    # ------------------------------------------------------------------
    # Step 2: Frozen Phase 18B DistilBERT Chunking & Masked Mean Pooling
    # ------------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_ID} from local HF cache on device={device}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model_bert = AutoModel.from_pretrained(MODEL_ID, local_files_only=True)
    model_bert.to(device)
    model_bert.eval()

    all_chunk_embeds: List[np.ndarray] = []
    all_chunk_meta: List[Dict] = []
    n_chunks_by_pid: Dict[int, int] = {}
    t_bert_start = time.perf_counter()

    for _, row in df_asr.iterrows():
        pid = int(row["Participant_ID"])
        text = str(row["asr_text"])
        chunk_texts, chunk_meta = chunk_transcript(
            tokenizer=tokenizer,
            text=text,
            participant_id=pid,
            split="test",
            chunk_size=CHUNK_SIZE,
            stride=STRIDE,
        )
        chunk_embeds = encode_chunks_with_pooling(
            model=model_bert,
            tokenizer=tokenizer,
            chunks=chunk_texts,
            batch_size=BATCH_SIZE,
            device=device,
        )
        n_chunks_by_pid[pid] = len(chunk_texts)
        all_chunk_embeds.append(chunk_embeds)
        all_chunk_meta.extend(chunk_meta)

    df_asr["n_chunks"] = df_asr["Participant_ID"].map(n_chunks_by_pid).astype(int)
    df_asr.to_csv(OUT_ASR_DIR / "test_asr_transcripts.csv", index=False)

    chunk_matrix = np.vstack(all_chunk_embeds).astype(np.float32)
    df_meta = pd.DataFrame(all_chunk_meta)
    assert np.all(np.isfinite(chunk_matrix)), "Non-finite values in Test ASR chunk embeddings!"
    assert len(chunk_matrix) == len(df_meta), "Chunk count mismatch!"
    print(
        f"Extracted {len(chunk_matrix)} DistilBERT chunks across N={len(df_asr)} Test participants "
        f"in {time.perf_counter() - t_bert_start:.2f}s.",
        flush=True,
    )

    df_enriched, df_audit = build_segment_assignments(df_meta)

    np.save(OUT_ASR_DIR / "distilbert_asr_chunk_embeddings.npy", chunk_matrix)
    df_meta.to_csv(OUT_ASR_DIR / "distilbert_asr_chunk_metadata.csv", index=False)
    df_enriched.to_csv(OUT_ASR_DIR / "distilbert_asr_chunk_metadata_enriched.csv", index=False)
    df_audit.to_csv(OUT_ASR_DIR / "distilbert_asr_segment_audit.csv", index=False)

    # ------------------------------------------------------------------
    # Step 3: Build Pooled Feature Matrices
    # ------------------------------------------------------------------
    test_pids_arr = df_asr["Participant_ID"].values.astype(int)
    rep_maps: Dict[str, Dict[int, np.ndarray]] = {
        "whole__median": {},
        "whole__mean_std": {},
        "concat__mean": {},
    }

    k_lt_3_counts: List[int] = []

    for pid_int in test_pids_arr:
        pid_int = int(pid_int)
        p_indices = df_enriched[df_enriched["Participant_ID"] == pid_int].index.values
        p_meta = df_enriched.loc[p_indices]
        p_embeds = chunk_matrix[p_indices]

        rep_maps["whole__median"][pid_int] = aggregate_median(p_embeds)
        rep_maps["whole__mean_std"][pid_int] = aggregate_mean_std(p_embeds)

        if len(p_embeds) < 3:
            k_lt_3_counts.append(int(len(p_embeds)))
            continue

        seg_embeds = {}
        for seg in ["early", "middle", "late"]:
            seg_idx = p_meta[p_meta["segment_rank"] == seg].index.values
            if len(seg_idx) > 0:
                local_idx = [np.where(p_indices == i)[0][0] for i in seg_idx]
                seg_embeds[seg] = p_embeds[local_idx]

        if all(seg in seg_embeds for seg in ["early", "middle", "late"]):
            v_concat = np.concatenate([
                aggregate_mean(seg_embeds["early"]),
                aggregate_mean(seg_embeds["middle"]),
                aggregate_mean(seg_embeds["late"]),
            ], axis=0)
            rep_maps["concat__mean"][pid_int] = v_concat

    expected_dims = {
        "whole__median": 768,
        "whole__mean_std": 1536,
        "concat__mean": 2304,
    }

    for rep_name, p_map in rep_maps.items():
        valid_pids = np.array([int(p) for p in test_pids_arr if int(p) in p_map], dtype=int)
        mat = np.array([p_map[int(p)] for p in valid_pids], dtype=np.float32)
        assert mat.ndim == 2 and mat.shape[1] == expected_dims[rep_name], (
            f"Unexpected shape for {rep_name}: {mat.shape}"
        )
        assert np.all(np.isfinite(mat)), f"Non-finite values in {rep_name}!"
        np.save(OUT_ASR_DIR / f"{rep_name}.npy", mat)
        pd.DataFrame({"Participant_ID": valid_pids}).to_csv(
            OUT_ASR_DIR / f"{rep_name}__pids.csv", index=False
        )
        print(f"Saved {rep_name}.npy: shape={mat.shape}", flush=True)

    # ------------------------------------------------------------------
    # Step 4: Aggregate Summary JSON (Zero PII / Transcripts)
    # ------------------------------------------------------------------
    n_empty = int((df_asr["hyp_words"] == 0).sum())
    n_concat_excluded = int(56 - len(rep_maps["concat__mean"]))

    summary = {
        "split": "test",
        "asr_model": model_name,
        "asr_hf_repo": str(cfg.get("hf_repo", "Systran/faster-whisper-small.en")),
        "distilbert_model": MODEL_ID,
        "chunk_size": CHUNK_SIZE,
        "stride": STRIDE,
        "N": int(len(df_asr)),
        "mean_wer": float(df_asr["wer"].mean()),
        "median_wer": float(df_asr["wer"].median()),
        "mean_cer": float(df_asr["cer"].mean()),
        "median_cer": float(df_asr["cer"].median()),
        "mean_rtf": float(df_asr["rtf"].mean()),
        "total_cpu_sec": float(df_asr["transcribe_sec"].sum()),
        "total_asr_wall_sec": round(total_asr_wall_sec, 2),
        "peak_rss_mb": float(df_asr["rss_mb"].max()),
        "n_empty": n_empty,
        "total_chunks": int(len(chunk_matrix)),
        "n_concat_complete": int(len(rep_maps["concat__mean"])),
        "n_concat_excluded": n_concat_excluded,
        "k_lt_3_chunk_counts": k_lt_3_counts,
        "shapes": {
            "whole__median": [int(len(rep_maps["whole__median"])), 768],
            "whole__mean_std": [int(len(rep_maps["whole__mean_std"])), 1536],
            "concat__mean": [int(len(rep_maps["concat__mean"])), 2304],
        },
        "nan_inf_check_passed": True,
    }
    (OUT_ASR_DIR / "test_asr_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"\nTest ASR + DistilBERT Complete! N={summary['N']}, "
        f"Mean WER={summary['mean_wer']:.4f}, Mean CER={summary['mean_cer']:.4f}, "
        f"Mean RTF={summary['mean_rtf']:.4f}, Peak RSS={summary['peak_rss_mb']:.1f} MB, "
        f"Total Chunks={summary['total_chunks']}, N_complete={summary['n_concat_complete']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
