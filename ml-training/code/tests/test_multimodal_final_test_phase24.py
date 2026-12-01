"""Phase 24 unit and integrity tests: One-Time Held-Out Test Evaluation & Model Export."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from data.split_loader import load_official_splits
from utils.metrics import compute_classification_metrics, compute_regression_metrics

ROOT = CODE_DIR.parent
DS_TEST = ROOT / "dataset" / "multimodal_final_test_v1"
OUT_TEST = ROOT / "outputs" / "multimodal_final_test_v1"


def test_phase24_outputs_and_manifest_exist() -> None:
    assert (OUT_TEST / "models" / "manifest.json").exists()
    assert (OUT_TEST / "reports" / "classification_test_metrics.csv").exists()
    assert (OUT_TEST / "reports" / "regression_test_metrics.csv").exists()
    assert (OUT_TEST / "reports" / "paired_bootstrap_test_deltas.csv").exists()
    assert (OUT_TEST / "reports" / "final_test_summary.json").exists()


def test_zero_test_pids_in_training_and_exact_test_alignment() -> None:
    splits = load_official_splits()
    test_set = set(splits.test_pids)
    manifest = json.loads((OUT_TEST / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["test_pids_in_training"] == 0
    assert manifest["train_dev_full_n"] == 219
    assert manifest["train_dev_concat_n"] == 211
    assert manifest["official_test_n"] == 56

    audio_pids = pd.read_csv(DS_TEST / "audio" / "test_audio_pids.csv")["Participant_ID"].tolist()
    asr_pids = pd.read_csv(DS_TEST / "asr" / "whole__median__pids.csv")["Participant_ID"].tolist()
    assert set(audio_pids) == test_set
    assert audio_pids == sorted(audio_pids) == asr_pids


def test_classification_test_metric_reproduction_and_prob_bounds() -> None:
    df_m = pd.read_csv(OUT_TEST / "reports" / "classification_test_metrics.csv")
    assert len(df_m) == 13
    for _, row in df_m.iterrows():
        pred_path = OUT_TEST / "predictions" / f"cls__{row['model_id']}__{row['condition']}.csv"
        assert pred_path.exists(), f"Missing {pred_path}"
        df_p = pd.read_csv(pred_path)
        assert len(df_p) == int(row["n_samples"])
        y_t = df_p["y_true"].to_numpy(dtype=int)
        y_s = df_p["y_score"].to_numpy(dtype=float)
        y_p = df_p["y_pred"].to_numpy(dtype=int)
        assert np.all(np.isfinite(y_s))
        assert np.all((y_s >= 0.0) & (y_s <= 1.0))
        m = compute_classification_metrics(y_t, y_p, y_score=y_s)
        assert abs(m.f1 - float(row["f1"])) < 1e-6
        assert abs(m.roc_auc - float(row["roc_auc"])) < 1e-6
        assert abs(m.average_precision - float(row["pr_auc"])) < 1e-6
        assert abs(m.balanced_accuracy - float(row["balanced_accuracy"])) < 1e-6


def test_regression_test_metric_reproduction_and_unclipped() -> None:
    df_m = pd.read_csv(OUT_TEST / "reports" / "regression_test_metrics.csv")
    assert len(df_m) == 7
    for _, row in df_m.iterrows():
        pred_path = OUT_TEST / "predictions" / f"reg__{row['model_id']}__{row['condition']}.csv"
        assert pred_path.exists(), f"Missing {pred_path}"
        df_p = pd.read_csv(pred_path)
        assert len(df_p) == int(row["n_samples"])
        y_t = df_p["y_true"].to_numpy(dtype=float)
        y_p = df_p["y_pred"].to_numpy(dtype=float)
        assert np.all(np.isfinite(y_p))
        m = compute_regression_metrics(y_t, y_p)
        assert abs(m.ccc - float(row["ccc"])) < 1e-6
        assert abs(m.rmse - float(row["rmse"])) < 1e-6
        assert abs(m.mae - float(row["mae"])) < 1e-6
        assert abs(m.r2 - float(row["r2"])) < 1e-6


def test_joblib_reload_parity_under_1e7() -> None:
    manifest = json.loads((OUT_TEST / "models" / "manifest.json").read_text(encoding="utf-8"))
    for name, info in manifest["models"].items():
        assert info["reload_max_diff"] < 1e-7, f"{name} reload_max_diff={info['reload_max_diff']}"
        mpath = OUT_TEST / "models" / info["file"]
        assert mpath.exists()
        bundle = joblib.load(mpath)
        assert isinstance(bundle, dict)
