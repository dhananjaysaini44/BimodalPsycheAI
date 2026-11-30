"""
Phase 22 Unit & Integration Tests: ASR Evaluation & Semantic Drift.

Tests:
1. Interval merging and participant-only audio slicing (clamping, discarding e <= s, no overlap duplication).
2. Empty and silent 16 kHz audio fallback in transcribe_audio_segment (with mocked WhisperModel).
3. WER/CER normalization, exact match, and empty hypothesis handling.
4. dev_asr_transcripts.csv strict quarantine (56 Dev PIDs, 0 Test/Train PIDs) and field integrity.
5. Drift outputs quarantine and < 1e-6 metric reproduction when drift_comparison_table.csv exists.
"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import soundfile as sf

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from asr_eval_v1.asr_transcriber import (
    TARGET_SR,
    compute_wer_cer,
    load_and_slice_participant_audio,
    merge_intervals,
    transcribe_audio_segment,
)
from core.config import DATASET_DIR, OUTPUTS_DIR
from data.split_loader import load_official_splits
from utils.metrics import compute_classification_metrics, compute_regression_metrics


class TestASREvalPhase22(unittest.TestCase):
    def test_merge_intervals_and_participant_only_slicing(self):
        self.assertEqual(merge_intervals([]), [])
        merged = merge_intervals([(1.0, 3.0), (0.0, 1.5), (3.0, 4.0), (5.0, 6.0)])
        self.assertEqual(merged, [(0.0, 4.0), (5.0, 6.0)])

        # Verify clamping, discarding e <= s, and non-overlapping slicing on a synthetic 3.0s WAV
        wav_dur = 3.0
        n_samples = int(TARGET_SR * wav_dur)
        rng = np.random.default_rng(7)
        audio = (0.1 * rng.standard_normal(n_samples)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            wav_path = tmp / "999_AUDIO.wav"
            csv_path = tmp / "999_Transcript.csv"
            sf.write(str(wav_path), audio, TARGET_SR)

            df_t = pd.DataFrame(
                [
                    {"Start_Time": -0.5, "End_Time": 0.5, "Text": "hello"},       # clamped to [0.0, 0.5]
                    {"Start_Time": 0.25, "End_Time": 1.0, "Text": "world"},       # overlaps -> merged [0.0, 1.0]
                    {"Start_Time": 1.5, "End_Time": 1.2, "Text": "invalid"},      # e < s -> discarded
                    {"Start_Time": 2.0, "End_Time": 2.0, "Text": "zero_len"},     # e == s -> discarded
                    {"Start_Time": 2.5, "End_Time": 5.0, "Text": "clamped_end"},  # clamped to [2.5, 3.0]
                ]
            )
            df_t.to_csv(csv_path, index=False)

            res = load_and_slice_participant_audio(999, wav_path, csv_path)
            self.assertEqual(res.num_raw_intervals, 3)
            self.assertEqual(res.num_merged_intervals, 2)
            self.assertAlmostEqual(res.wav_duration_sec, 3.0, places=5)
            # Expected merged duration: [0.0, 1.0] (1.0s) + [2.5, 3.0] (0.5s) = 1.5s
            self.assertAlmostEqual(res.sliced_duration_sec, 1.5, places=4)
            self.assertEqual(len(res.audio), int(round(1.5 * TARGET_SR)))

    def test_empty_and_silent_audio_fallback(self):
        mock_model = MagicMock()

        empty_audio = np.zeros(0, dtype=np.float32)
        text_empty, elapsed_empty, rss_empty = transcribe_audio_segment(mock_model, empty_audio)
        self.assertEqual(text_empty, "")
        self.assertGreaterEqual(elapsed_empty, 0.0)
        self.assertGreater(rss_empty, 0.0)

        silent_audio = np.zeros(TARGET_SR, dtype=np.float32)
        text_silent, elapsed_silent, rss_silent = transcribe_audio_segment(mock_model, silent_audio)
        self.assertEqual(text_silent, "")
        self.assertGreaterEqual(elapsed_silent, 0.0)
        self.assertGreater(rss_silent, 0.0)

        mock_model.transcribe.assert_not_called()

        # Non-silent waveform invokes transcribe and joins segment text cleanly
        voiced_audio = np.full(TARGET_SR // 2, 0.05, dtype=np.float32)
        mock_model.transcribe.return_value = (
            [SimpleNamespace(text=" hello "), SimpleNamespace(text=""), SimpleNamespace(text=" world ")],
            SimpleNamespace(language="en"),
        )
        text_voiced, _, _ = transcribe_audio_segment(mock_model, voiced_audio)
        self.assertEqual(text_voiced, "hello world")
        mock_model.transcribe.assert_called_once()

    def test_wer_cer_calculation(self):
        # Normalization + exact match
        res_exact = compute_wer_cer("Hello,   WORLD!", "hello world")
        self.assertEqual(res_exact["wer"], 0.0)
        self.assertEqual(res_exact["cer"], 0.0)
        self.assertEqual(res_exact["ref_words"], 2)
        self.assertEqual(res_exact["hyp_words"], 2)

        # Empty hypothesis
        res_empty_hyp = compute_wer_cer("hello world", "")
        self.assertEqual(res_empty_hyp["wer"], 1.0)
        self.assertEqual(res_empty_hyp["cer"], 1.0)
        self.assertEqual(res_empty_hyp["ref_words"], 2)
        self.assertEqual(res_empty_hyp["hyp_words"], 0)

        # Empty reference + empty hypothesis
        res_both_empty = compute_wer_cer("", "")
        self.assertEqual(res_both_empty["wer"], 0.0)
        self.assertEqual(res_both_empty["cer"], 0.0)

    def test_dev_asr_transcripts_quarantine_and_integrity(self):
        csv_path = DATASET_DIR / "asr_eval_v1" / "dev_asr_transcripts.csv"
        if not csv_path.exists():
            self.skipTest("dev_asr_transcripts.csv not yet generated.")

        splits = load_official_splits()
        test_set = set(splits.test_pids)
        train_set = set(splits.train_pids)
        dev_set = set(splits.dev_pids)

        df = pd.read_csv(csv_path)
        self.assertEqual(len(df), 56)
        self.assertTrue((df["split"] == "dev").all())

        pids = set(df["Participant_ID"].astype(int))
        self.assertEqual(len(pids), 56)
        self.assertTrue(pids.isdisjoint(test_set))
        self.assertTrue(pids.isdisjoint(train_set))
        self.assertEqual(pids, dev_set)

        asr_texts = df["asr_text"].fillna("").astype(str).str.strip()
        self.assertTrue((asr_texts.str.len() > 0).all())

        for col in ("wer", "cer", "rtf"):
            vals = df[col].to_numpy(dtype=float)
            self.assertTrue(np.isfinite(vals).all(), msg=f"Non-finite values in {col}")
            self.assertTrue((vals >= 0.0).all(), msg=f"Negative values in {col}")

    def test_distilbert_shape_parity(self):
        asr_dir = DATASET_DIR / "asr_eval_v1"
        chunk_emb_path = asr_dir / "distilbert_asr_chunk_embeddings.npy"
        whole_med_path = asr_dir / "distilbert_features" / "dev" / "whole__median.npy"
        if not (chunk_emb_path.exists() and whole_med_path.exists()):
            self.skipTest("Phase 22 DistilBERT ASR embeddings not yet generated.")

        chunk_emb = np.load(chunk_emb_path)
        self.assertEqual(chunk_emb.shape, (434, 768))
        self.assertTrue(np.isfinite(chunk_emb).all())

        whole_med = np.load(whole_med_path)
        self.assertEqual(whole_med.shape, (56, 768))
        self.assertTrue(np.isfinite(whole_med).all())

    def test_drift_outputs_quarantine_and_metric_reproduction(self):
        drift_dir = OUTPUTS_DIR / "asr_eval_v1" / "drift"
        table_path = drift_dir / "drift_comparison_table.csv"
        if not table_path.exists():
            self.skipTest("Phase 22 drift comparison outputs not yet generated.")

        splits = load_official_splits()
        test_set = set(splits.test_pids)

        # Quarantine check across all CSVs in drift directory
        pred_csvs = [p for p in drift_dir.rglob("*.csv") if p != table_path]
        self.assertGreater(len(pred_csvs), 0, "Expected drift prediction CSVs alongside drift_comparison_table.csv")
        for p in pred_csvs:
            df_p = pd.read_csv(p)
            if "Participant_ID" in df_p.columns:
                self.assertTrue(set(df_p["Participant_ID"].astype(int)).isdisjoint(test_set), msg=f"Test PID leak in {p}")

        cls_files = {
            "whole__median": drift_dir / "dev_cls__whole__median__ref_vs_asr.csv",
            "concat__mean": drift_dir / "dev_cls__concat__mean__ref_vs_asr.csv",
        }
        reg_files = {
            "whole__mean_std": drift_dir / "dev_reg__whole__mean_std__ref_vs_asr.csv",
            "middle__mean": drift_dir / "dev_reg__middle__mean__ref_vs_asr.csv",
        }

        df_table = pd.read_csv(table_path)
        verified_rows = 0
        for _, row in df_table.iterrows():
            rep = str(row["representation"])
            task = str(row["task"]).lower()
            source = str(row["source"])

            if task == "classification":
                # Native (N=54) concat__mean rows are not stored in the N=53 paired ref_vs_asr CSV
                if rep == "concat__mean" and source in ("Reference", "ASR"):
                    continue
                df_dev = pd.read_csv(cls_files[rep])
                self.assertEqual(len(df_dev), int(row["n_dev"]))
                self.assertTrue(set(df_dev["Participant_ID"].astype(int)).isdisjoint(test_set))

                suffix = "ref" if source.startswith("Reference") else "asr"
                m = compute_classification_metrics(
                    df_dev["y_true"],
                    df_dev[f"y_pred_{suffix}"],
                    df_dev[f"y_score_{suffix}"],
                )
                self.assertLess(abs(m.f1 - float(row["f1"])), 1e-6)
                self.assertLess(abs(m.balanced_accuracy - float(row["balanced_accuracy"])), 1e-6)
                self.assertLess(abs(m.roc_auc - float(row["roc_auc"])), 1e-6)
                verified_rows += 1

            elif task == "regression":
                df_dev = pd.read_csv(reg_files[rep])
                self.assertEqual(len(df_dev), int(row["n_dev"]))
                self.assertTrue(set(df_dev["Participant_ID"].astype(int)).isdisjoint(test_set))

                suffix = "ref" if source.startswith("Reference") else "asr"
                m = compute_regression_metrics(df_dev["y_true"], df_dev[f"y_hat_{suffix}"])
                self.assertLess(abs(m.ccc - float(row["ccc"])), 1e-6)
                self.assertLess(abs(m.rmse - float(row["rmse"])), 1e-6)
                self.assertLess(abs(m.mae - float(row["mae"])), 1e-6)
                verified_rows += 1

        self.assertEqual(verified_rows, 8)


if __name__ == "__main__":
    unittest.main()
