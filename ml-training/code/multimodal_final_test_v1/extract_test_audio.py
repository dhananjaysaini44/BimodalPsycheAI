"""
Phase 24: Official E-DAIC Test (N=56) Raw-Audio Feature Extraction.

Reuses raw_audio_parity_v1/extractors.py verbatim to extract 124-d
raw_combined_mfcc_egemaps features (78-d librosa MFCC + 46-d openSMILE eGeMAPS,
mean_std pooling with ddof=1) for all N=56 official Test participants.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import DATA_DIR, DATASET_DIR
from data.split_loader import load_official_splits
from raw_audio_parity_v1.extractors import extract_participant_pooled

OUT_DIR = DATASET_DIR / "multimodal_final_test_v1" / "audio"
REF_CSV = DATASET_DIR / "raw_audio_parity_v1" / "raw_combined__mean_std.csv"
MAX_WORKERS = 6


def _extract_worker(pid: int) -> Dict[str, object]:
    wav_path = DATA_DIR / f"{pid}_P" / f"{pid}_AUDIO.wav"
    res = extract_participant_pooled(pid, wav_path)
    return {"pid": pid, "res": res}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_official_splits()
    test_pids = sorted(int(p) for p in splits.test_pids)
    train_set = set(int(p) for p in splits.train_pids)
    dev_set = set(int(p) for p in splits.dev_pids)

    assert len(test_pids) == 56, f"Expected 56 test PIDs, got {len(test_pids)}"
    assert test_pids == sorted(test_pids), "Test PIDs must be sorted ascending"
    assert len(set(test_pids) & train_set) == 0, "Test PIDs overlap with train"
    assert len(set(test_pids) & dev_set) == 0, "Test PIDs overlap with dev"

    print(
        f"Starting parallel extraction for {len(test_pids)} Test participants "
        f"(max_workers={MAX_WORKERS})...",
        flush=True,
    )
    t_start = time.perf_counter()

    results_by_pid: Dict[int, object] = {}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(_extract_worker, pid): pid for pid in test_pids}
        done_count = 0
        for fut in as_completed(futures):
            out = fut.result()
            pid = int(out["pid"])
            results_by_pid[pid] = out["res"]
            done_count += 1
            if done_count % 14 == 0 or done_count == len(test_pids):
                elapsed = time.perf_counter() - t_start
                print(
                    f"  Progress: {done_count}/{len(test_pids)} participants ({elapsed:.1f}s elapsed)",
                    flush=True,
                )

    first_res = results_by_pid[test_pids[0]]
    comb_cols: List[str] = list(first_res.mfcc_feature_names) + list(first_res.egemaps_feature_names)
    assert len(comb_cols) == 124, f"Expected 124 feature columns, got {len(comb_cols)}"

    # Verify exact 124-column match against reference Train+Dev CSV
    ref_cols = pd.read_csv(REF_CSV, nrows=0).columns.tolist()
    ref_feat_cols = ref_cols[4:]
    assert len(ref_feat_cols) == 124, f"Expected 124 reference columns, got {len(ref_feat_cols)}"
    assert comb_cols == ref_feat_cols, "Feature column names/order mismatch against raw_combined__mean_std.csv"

    rows = [results_by_pid[pid].combined_pooled.astype(np.float64) for pid in test_pids]
    X_test = np.vstack(rows).astype(np.float64)
    assert X_test.shape == (56, 124), f"Unexpected array shape: {X_test.shape}"

    nan_count = int(np.isnan(X_test).sum())
    inf_count = int(np.isinf(X_test).sum())
    assert nan_count == 0 and inf_count == 0, f"Non-finite values detected: nan={nan_count}, inf={inf_count}"

    # Save outputs
    np.save(OUT_DIR / "test_audio_combined_124.npy", X_test)

    df_feats = pd.DataFrame(X_test, columns=comb_cols)
    df_feats.insert(0, "Participant_ID", test_pids)
    df_feats.to_csv(OUT_DIR / "test_audio_combined_124.csv", index=False)

    df_pids = pd.DataFrame({"Participant_ID": test_pids})
    df_pids.to_csv(OUT_DIR / "test_audio_pids.csv", index=False)

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    summary = {
        "n_participants": int(X_test.shape[0]),
        "n_features": int(X_test.shape[1]),
        "shape": list(X_test.shape),
        "dtype": str(X_test.dtype),
        "csv_column_count": int(df_feats.shape[1]),
        "pids_sorted_ascending": True,
        "column_order_matches_reference": True,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "max_workers": MAX_WORKERS,
        "elapsed_sec": elapsed_sec,
    }
    (OUT_DIR / "test_audio_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"Extraction complete in {elapsed_sec:.2f}s. "
        f"Shape={X_test.shape}, NaNs={nan_count}, Infs={inf_count}. "
        f"Saved to {OUT_DIR}",
        flush=True,
    )


if __name__ == "__main__":
    main()
