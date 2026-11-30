"""
Phase 21 Unit & Integration Tests: Raw-Audio Feature Parity & Modality Comparison.

Tests:
1. Synthetic audio extraction shapes, column counts (39-d MFCC, 23-d eGeMAPS), and finiteness.
2. Unbiased sample standard deviation (ddof=1) mean_std pooling math.
3. Extracted Train/Dev datasets (N=219) integrity and strict Test split (N=56) quarantine.
4. Prediction artifact quarantine and < 1e-6 metric reproduction against summary CSVs.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
ML_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import DATASET_DIR, OUTPUTS_DIR
from data.pooling import STD_DDOF, pool_sequence
from data.split_loader import load_official_splits
from raw_audio_parity_v1.extractors import (
    extract_librosa_mfcc_frames,
    extract_opensmile_egemaps_frames,
)
from utils.metrics import compute_classification_metrics, compute_regression_metrics


class TestRawAudioParityPhase21(unittest.TestCase):
    def test_synthetic_extractor_shapes_and_finiteness(self):
        sr = 16000
        t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        rng = np.random.default_rng(42)
        sig = (0.3 * np.sin(2 * np.pi * 220.0 * t) + 0.05 * rng.standard_normal(len(t))).astype(np.float32)

        mfcc_frames, mfcc_names, mfcc_nf = extract_librosa_mfcc_frames(sig, sr)
        self.assertEqual(mfcc_frames.ndim, 2)
        self.assertEqual(mfcc_frames.shape[1], 39)
        self.assertEqual(len(mfcc_names), 39)
        self.assertEqual(mfcc_nf, 0)
        self.assertTrue(np.isfinite(mfcc_frames).all())
        self.assertGreaterEqual(mfcc_frames.shape[0], 195)

        eg_frames, eg_names, eg_nf = extract_opensmile_egemaps_frames(sig, sr)
        self.assertEqual(eg_frames.ndim, 2)
        self.assertEqual(eg_frames.shape[1], 23)
        self.assertEqual(len(eg_names), 23)
        self.assertEqual(eg_nf, 0)
        self.assertTrue(np.isfinite(eg_frames).all())
        self.assertGreaterEqual(eg_frames.shape[0], 190)

    def test_mean_std_pooling_ddof1_math(self):
        X = np.array([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]], dtype=np.float32)
        pooled = pool_sequence(X, "mean_std", ddof=STD_DDOF)
        self.assertEqual(pooled.shape, (4,))
        np.testing.assert_allclose(pooled[:2], np.array([3.0, 6.0]), atol=1e-6)
        np.testing.assert_allclose(pooled[2:], np.array([2.0, 4.0]), atol=1e-6)

        X_single = np.array([[4.0, 7.0]], dtype=np.float32)
        pooled_single = pool_sequence(X_single, "mean_std", ddof=STD_DDOF)
        np.testing.assert_allclose(pooled_single, np.array([4.0, 7.0, 0.0, 0.0]), atol=1e-6)

    def test_extracted_datasets_quarantine_and_dimensions(self):
        ds_dir = DATASET_DIR / "raw_audio_parity_v1"
        if not ds_dir.exists():
            self.skipTest("Phase 21 extracted datasets not yet generated.")

        splits = load_official_splits()
        test_set = set(splits.test_pids)

        expected = [
            ("raw_mfcc__mean_std.csv", 78),
            ("raw_egemaps__mean_std.csv", 46),
            ("raw_combined__mean_std.csv", 124),
        ]
        for fname, dim in expected:
            df = pd.read_csv(ds_dir / fname)
            self.assertEqual(len(df), 219)
            self.assertEqual(int((df["split"] == "train").sum()), 163)
            self.assertEqual(int((df["split"] == "dev").sum()), 56)
            self.assertTrue(set(df["Participant_ID"]).isdisjoint(test_set))
            self.assertEqual(df.shape[1] - 4, dim)
            self.assertTrue(np.isfinite(df.iloc[:, 4:].to_numpy()).all())

    def test_prediction_quarantine_and_metric_reproduction(self):
        out_dir = OUTPUTS_DIR / "raw_audio_parity_v1"
        cls_sum_path = out_dir / "summaries" / "classification_summary.csv"
        reg_sum_path = out_dir / "summaries" / "regression_summary.csv"
        if not (cls_sum_path.exists() and reg_sum_path.exists()):
            self.skipTest("Phase 21 benchmark summaries not yet generated.")

        splits = load_official_splits()
        test_set = set(splits.test_pids)

        df_cls = pd.read_csv(cls_sum_path)
        for _, row in df_cls.iterrows():
            rep = row["representation"]
            mode = row["threshold_mode"]
            col = "y_pred_tau0" if mode == "default_tau0" else "y_pred_cal"

            df_oof = pd.read_csv(out_dir / "predictions" / f"{rep}__linear_svc__train_oof.csv")
            df_dev = pd.read_csv(out_dir / "predictions" / f"{rep}__linear_svc__dev.csv")
            self.assertTrue(set(df_oof["Participant_ID"]).isdisjoint(test_set))
            self.assertTrue(set(df_dev["Participant_ID"]).isdisjoint(test_set))

            m_oof = compute_classification_metrics(df_oof["y_true"], df_oof[col], df_oof["y_score"])
            m_dev = compute_classification_metrics(df_dev["y_true"], df_dev[col], df_dev["y_score"])
            self.assertLess(abs(m_oof.f1 - row["oof_f1"]), 1e-6)
            self.assertLess(abs(m_dev.f1 - row["dev_f1"]), 1e-6)
            self.assertLess(abs(m_dev.balanced_accuracy - row["dev_balanced_accuracy"]), 1e-6)
            self.assertLess(abs(m_dev.roc_auc - row["dev_roc_auc"]), 1e-6)

        df_reg = pd.read_csv(reg_sum_path)
        for _, row in df_reg.iterrows():
            rep = row["representation"]
            mdl = row["model"]

            df_oof = pd.read_csv(out_dir / "predictions" / f"{rep}__{mdl}__train_oof.csv")
            df_dev = pd.read_csv(out_dir / "predictions" / f"{rep}__{mdl}__dev.csv")
            self.assertTrue(set(df_oof["Participant_ID"]).isdisjoint(test_set))
            self.assertTrue(set(df_dev["Participant_ID"]).isdisjoint(test_set))

            m_oof = compute_regression_metrics(df_oof["y_true"], df_oof["y_pred"])
            m_dev = compute_regression_metrics(df_dev["y_true"], df_dev["y_pred"])
            self.assertLess(abs(m_oof.ccc - row["oof_ccc"]), 1e-6)
            self.assertLess(abs(m_dev.ccc - row["dev_ccc"]), 1e-6)
            self.assertLess(abs(m_dev.rmse - row["dev_rmse"]), 1e-6)
            self.assertLess(abs(m_dev.mae - row["dev_mae"]), 1e-6)


if __name__ == "__main__":
    unittest.main()
