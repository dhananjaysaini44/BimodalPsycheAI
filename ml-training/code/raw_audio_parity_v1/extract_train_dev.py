"""
Phase 21 Step 3A: Full Train (N=163) and Dev (N=56) Raw-Audio Feature Extraction.

Strictly quarantined from official Test (N=56, IDs 600-718 test split).
Parallelized across 6 CPU workers using ProcessPoolExecutor.
Writes pooled mean_std (ddof=1) datasets to ml-training/dataset/raw_audio_parity_v1/.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
ML_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import DATA_DIR, DATASET_DIR, TARGET_CLASSIFICATION, TARGET_REGRESSION
from data.split_loader import load_official_splits
from raw_audio_parity_v1.extractors import extract_participant_pooled

OUT_DATASET_DIR = DATASET_DIR / "raw_audio_parity_v1"
OUT_DATASET_DIR.mkdir(parents=True, exist_ok=True)
MAX_WORKERS = 6


def _extract_worker(item: Tuple[int, str, int, float]) -> Dict[str, object]:
    pid, split_name, y_bin, y_score = item
    wav_path = DATA_DIR / f"{pid}_P" / f"{pid}_AUDIO.wav"
    res = extract_participant_pooled(pid, wav_path)
    return {
        "pid": pid,
        "split": split_name,
        "y_bin": y_bin,
        "y_score": y_score,
        "res": res,
    }


def main() -> None:
    splits = load_official_splits()
    train_pids = list(splits.train_pids)
    dev_pids = list(splits.dev_pids)
    test_set = set(splits.test_pids)

    # Strict quarantine assertion
    assert len(train_pids) == 163
    assert len(dev_pids) == 56
    assert len(set(train_pids) & test_set) == 0
    assert len(set(dev_pids) & test_set) == 0

    labels_df = splits.labels_df
    tasks: List[Tuple[int, str, int, float]] = []
    for split_name, pids in [("train", train_pids), ("dev", dev_pids)]:
        for pid in pids:
            row = labels_df.loc[pid]
            tasks.append((
                int(pid),
                split_name,
                int(row[TARGET_CLASSIFICATION]),
                float(row[TARGET_REGRESSION]),
            ))

    print(f"Starting parallel extraction for {len(tasks)} Train+Dev participants (max_workers={MAX_WORKERS})...", flush=True)
    t_start = time.perf_counter()

    results_by_pid: Dict[int, Dict[str, object]] = {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_extract_worker, t): t[0] for t in tasks}
        done_count = 0
        for fut in as_completed(futures):
            out = fut.result()
            pid = int(out["pid"])
            results_by_pid[pid] = out
            done_count += 1
            if done_count % 20 == 0 or done_count == len(tasks):
                elapsed = time.perf_counter() - t_start
                print(f"  Progress: {done_count}/{len(tasks)} participants ({elapsed:.1f}s elapsed)", flush=True)

    ordered_pids = [t[0] for t in tasks]
    first_res = results_by_pid[ordered_pids[0]]["res"]
    mfcc_cols = list(first_res.mfcc_feature_names)
    eg_cols = list(first_res.egemaps_feature_names)
    comb_cols = mfcc_cols + eg_cols

    meta_rows = []
    mfcc_rows = []
    eg_rows = []
    comb_rows = []
    telemetry_rows = []

    for pid in ordered_pids:
        entry = results_by_pid[pid]
        res = entry["res"]
        meta = {
            "Participant_ID": pid,
            "split": entry["split"],
            TARGET_CLASSIFICATION: entry["y_bin"],
            TARGET_REGRESSION: entry["y_score"],
        }
        meta_rows.append(meta)
        mfcc_rows.append(res.mfcc_pooled)
        eg_rows.append(res.egemaps_pooled)
        comb_rows.append(res.combined_pooled)
        telemetry_rows.append({
            "Participant_ID": pid,
            "split": entry["split"],
            "duration_sec": round(res.duration_sec, 3),
            "mfcc_frames": res.mfcc_frames,
            "egemaps_frames": res.egemaps_frames,
            "load_time_sec": round(res.load_time_sec, 4),
            "mfcc_time_sec": round(res.mfcc_time_sec, 4),
            "egemaps_time_sec": round(res.egemaps_time_sec, 4),
            "total_time_sec": round(res.total_time_sec, 4),
            "rss_mb": round(res.rss_mb, 2),
            "warnings": "; ".join(res.warnings) if res.warnings else "none",
        })

    df_meta = pd.DataFrame(meta_rows)

    df_mfcc = pd.concat([df_meta, pd.DataFrame(np.vstack(mfcc_rows), columns=mfcc_cols)], axis=1)
    df_eg = pd.concat([df_meta, pd.DataFrame(np.vstack(eg_rows), columns=eg_cols)], axis=1)
    df_comb = pd.concat([df_meta, pd.DataFrame(np.vstack(comb_rows), columns=comb_cols)], axis=1)
    df_tel = pd.DataFrame(telemetry_rows)

    # Final integrity checks
    for name, df in [("mfcc", df_mfcc), ("egemaps", df_eg), ("combined", df_comb)]:
        assert len(df) == 219
        assert set(df["Participant_ID"]).isdisjoint(test_set)
        feat_vals = df.iloc[:, 4:].to_numpy()
        assert np.isfinite(feat_vals).all(), f"Non-finite values in {name}"

    df_mfcc.to_csv(OUT_DATASET_DIR / "raw_mfcc__mean_std.csv", index=False)
    df_eg.to_csv(OUT_DATASET_DIR / "raw_egemaps__mean_std.csv", index=False)
    df_comb.to_csv(OUT_DATASET_DIR / "raw_combined__mean_std.csv", index=False)
    df_tel.to_csv(OUT_DATASET_DIR / "extraction_telemetry.csv", index=False)

    total_wall = time.perf_counter() - t_start
    manifest = {
        "total_participants": 219,
        "train_count": 163,
        "dev_count": 56,
        "test_count_excluded": 56,
        "wall_time_sec": round(total_wall, 2),
        "max_workers": MAX_WORKERS,
        "dimensions": {"raw_mfcc": len(mfcc_cols), "raw_egemaps": len(eg_cols), "raw_combined": len(comb_cols)},
        "mean_session_cpu_sec": float(df_tel["total_time_sec"].mean()),
        "mean_mfcc_sec": float(df_tel["mfcc_time_sec"].mean()),
        "mean_egemaps_sec": float(df_tel["egemaps_time_sec"].mean()),
        "peak_worker_rss_mb": float(df_tel["rss_mb"].max()),
    }
    (OUT_DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Extraction complete in {total_wall:.1f}s. Saved to {OUT_DATASET_DIR}", flush=True)


if __name__ == "__main__":
    main()
