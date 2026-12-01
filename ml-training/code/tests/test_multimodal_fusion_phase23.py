"""
Phase 23 Unit & Integration Tests: Multimodal Fusion (Audio + Text).

Tests Stage 2 (unimodal freeze & canonical dataset artifacts) always, and
Stage 3 (classification_fusion & regression_fusion outputs) when present:
1. Strict Test Split Quarantine: zero official Test PIDs (N=56) in any .csv,
   .npy, or .json under dataset/multimodal_fusion_v1/ or outputs/multimodal_fusion_v1/.
2. Exact PID alignment, ascending order, and zero NaNs/Infs in
   canonical_train_folds_163.csv, train_labels_163.csv, dev_labels_56.csv,
   and audio .npy files.
3. concat__mean missing-segment alignment: Train N=157 (missing [357, 385, 601,
   654, 673, 692]), Dev Ref N=54 (missing [300, 473]), Dev ASR N=54 (missing
   [473, 670]) with zero silent imputation.
4. Probability bounds [0, 1] on all y_prob columns in classification frozen CSVs.
5. Unclipped regression predictions (no [0, 24] clipping) and < 1e-6 metric
   recomputation from saved unimodal prediction CSVs against
   unimodal_freeze_summary.json.
6. Zero-leakage CV check: canonical_train_folds_163.csv has 5 folds matching
   StratifiedKFold(n_splits=5, shuffle=True, random_state=42) and KFold(5, 42),
   with zero Dev/Test PIDs.
7. Stage 3 classification & regression fusion outputs (when generated):
   quarantine, probability bounds, unclipped regression, and < 1e-6 metric
   recomputation from saved prediction CSVs.
"""

import json
import sys
import unittest
from pathlib import Path
from typing import Any, List, Set

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, StratifiedKFold

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import (
    DATASET_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TARGET_CLASSIFICATION,
    TARGET_REGRESSION,
)
from data.split_loader import load_official_splits
from utils.metrics import compute_classification_metrics, compute_regression_metrics

FUSION_DS_DIR = DATASET_DIR / "multimodal_fusion_v1"
FUSION_OUT_DIR = OUTPUTS_DIR / "multimodal_fusion_v1"
FROZEN_OUT_DIR = FUSION_OUT_DIR / "unimodal_frozen"
CLS_OUT_DIR = FUSION_OUT_DIR / "classification"
REG_OUT_DIR = FUSION_OUT_DIR / "regression"


def _collect_json_pid_ints(obj: Any, parent_key: str = "") -> List[int]:
    """Recursively collects integer values under keys referencing PIDs."""
    found: List[int] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.extend(_collect_json_pid_ints(v, str(k)))
    elif isinstance(obj, list):
        for item in obj:
            found.extend(_collect_json_pid_ints(item, parent_key))
    elif isinstance(obj, int) and not isinstance(obj, bool):
        key_l = parent_key.lower()
        if "pid" in key_l or "participant" in key_l:
            found.append(obj)
    return found


def _assert_no_test_pids_in_dir(root_dir: Path, test_pids: Set[int]) -> None:
    """Verifies zero official Test PIDs appear in any .csv, .npy, or .json under root_dir."""
    if not root_dir.exists():
        return

    for csv_path in sorted(root_dir.rglob("*.csv")):
        df = pd.read_csv(csv_path)
        for col in df.columns:
            col_l = col.lower()
            if "pid" in col_l or "participant" in col_l:
                vals = pd.to_numeric(df[col], errors="coerce").dropna().astype(int).tolist()
                overlap = set(vals) & test_pids
                assert not overlap, f"Test PID leakage in {csv_path} ({col}): {sorted(overlap)}"

    for npy_path in sorted(root_dir.rglob("*.npy")):
        arr = np.load(npy_path, allow_pickle=False)
        assert np.isfinite(arr).all(), f"Non-finite values in {npy_path}"
        if arr.dtype.kind in ("i", "u"):
            overlap = set(arr.ravel().astype(int).tolist()) & test_pids
            assert not overlap, f"Test PID leakage in {npy_path}: {sorted(overlap)}"
        else:
            # Feature matrices must never have total=275 rows
            assert arr.shape[0] in (163, 157, 56, 54), (
                f"Unexpected row count {arr.shape[0]} in {npy_path}"
            )

    for json_path in sorted(root_dir.rglob("*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        pid_ints = _collect_json_pid_ints(data)
        overlap = set(pid_ints) & test_pids
        assert not overlap, f"Test PID leakage in {json_path}: {sorted(overlap)}"


class TestMultimodalFusionPhase23(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = load_official_splits()
        cls.train_pids = sorted(cls.splits.train_pids)
        cls.dev_pids = sorted(cls.splits.dev_pids)
        cls.test_pids = set(cls.splits.test_pids)
        cls.train_set = set(cls.train_pids)
        cls.dev_set = set(cls.dev_pids)

    def test_strict_test_split_quarantine_all_fusion_artifacts(self) -> None:
        self.assertEqual(len(self.test_pids), 56)
        self.assertEqual(len(self.train_pids), 163)
        self.assertEqual(len(self.dev_pids), 56)

        _assert_no_test_pids_in_dir(FUSION_DS_DIR, self.test_pids)
        _assert_no_test_pids_in_dir(FUSION_OUT_DIR, self.test_pids)

    def test_canonical_dataset_alignment_order_and_finiteness(self) -> None:
        df_folds = pd.read_csv(FUSION_DS_DIR / "canonical_train_folds_163.csv")
        df_tr = pd.read_csv(FUSION_DS_DIR / "train_labels_163.csv")
        df_dv = pd.read_csv(FUSION_DS_DIR / "dev_labels_56.csv")

        self.assertEqual(list(df_folds.columns), ["Participant_ID", "cls_fold", "reg_fold"])
        self.assertEqual(list(df_tr.columns), ["Participant_ID", TARGET_CLASSIFICATION, TARGET_REGRESSION])
        self.assertEqual(list(df_dv.columns), ["Participant_ID", TARGET_CLASSIFICATION, TARGET_REGRESSION])

        self.assertEqual(len(df_folds), 163)
        self.assertEqual(len(df_tr), 163)
        self.assertEqual(len(df_dv), 56)

        for name, df in [("folds", df_folds), ("train_labels", df_tr), ("dev_labels", df_dv)]:
            self.assertFalse(df.isna().any().any(), f"NaNs in {name}")
            pids = df["Participant_ID"].to_numpy(dtype=np.int64)
            self.assertTrue(np.array_equal(pids, np.sort(pids)), f"PIDs not ascending in {name}")
            self.assertEqual(len(np.unique(pids)), len(pids), f"Duplicate PIDs in {name}")

        self.assertEqual(df_folds["Participant_ID"].tolist(), self.train_pids)
        self.assertEqual(df_tr["Participant_ID"].tolist(), self.train_pids)
        self.assertEqual(df_dv["Participant_ID"].tolist(), self.dev_pids)

        # Verify ground-truth labels match official labels_df
        labels_df = self.splits.labels_df
        np.testing.assert_array_equal(
            df_tr[TARGET_CLASSIFICATION].to_numpy(dtype=np.int64),
            labels_df.loc[self.train_pids, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64),
        )
        np.testing.assert_allclose(
            df_tr[TARGET_REGRESSION].to_numpy(dtype=np.float32),
            labels_df.loc[self.train_pids, TARGET_REGRESSION].to_numpy(dtype=np.float32),
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            df_dv[TARGET_CLASSIFICATION].to_numpy(dtype=np.int64),
            labels_df.loc[self.dev_pids, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64),
        )
        np.testing.assert_allclose(
            df_dv[TARGET_REGRESSION].to_numpy(dtype=np.float32),
            labels_df.loc[self.dev_pids, TARGET_REGRESSION].to_numpy(dtype=np.float32),
            atol=1e-6,
        )

        # Audio .npy shapes, finiteness, and exact alignment with Phase 21 CSVs
        expected_audio = [
            ("audio_combined_train.npy", (163, 124), "raw_combined__mean_std.csv", "train"),
            ("audio_combined_dev.npy", (56, 124), "raw_combined__mean_std.csv", "dev"),
            ("audio_mfcc_train.npy", (163, 78), "raw_mfcc__mean_std.csv", "train"),
            ("audio_mfcc_dev.npy", (56, 78), "raw_mfcc__mean_std.csv", "dev"),
            ("audio_egemaps_train.npy", (163, 46), "raw_egemaps__mean_std.csv", "train"),
            ("audio_egemaps_dev.npy", (56, 46), "raw_egemaps__mean_std.csv", "dev"),
        ]
        audio_src_dir = DATASET_DIR / "raw_audio_parity_v1"
        for npy_name, exp_shape, src_csv, split_name in expected_audio:
            arr = np.load(FUSION_DS_DIR / npy_name)
            self.assertEqual(arr.shape, exp_shape, f"Shape mismatch for {npy_name}")
            self.assertTrue(np.isfinite(arr).all(), f"Non-finite values in {npy_name}")

            df_src = pd.read_csv(audio_src_dir / src_csv)
            df_sub = df_src[df_src["split"] == split_name].sort_values("Participant_ID").reset_index(drop=True)
            exp_pids = self.train_pids if split_name == "train" else self.dev_pids
            self.assertEqual(df_sub["Participant_ID"].astype(int).tolist(), exp_pids)
            np.testing.assert_allclose(arr, df_sub.iloc[:, 4:].to_numpy(dtype=np.float32), rtol=0, atol=1e-6)

    def test_zero_leakage_cv_folds_match_seed42_stratified_and_kfold(self) -> None:
        df_folds = pd.read_csv(FUSION_DS_DIR / "canonical_train_folds_163.csv")
        df_tr = pd.read_csv(FUSION_DS_DIR / "train_labels_163.csv")
        pids_tr = df_folds["Participant_ID"].to_numpy(dtype=np.int64)
        y_bin = df_tr[TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)

        # Strictly no Dev or Test PIDs in CV folds
        self.assertTrue(set(pids_tr).isdisjoint(self.dev_set))
        self.assertTrue(set(pids_tr).isdisjoint(self.test_pids))
        self.assertEqual(set(df_folds["cls_fold"].unique()), {1, 2, 3, 4, 5})
        self.assertEqual(set(df_folds["reg_fold"].unique()), {1, 2, 3, 4, 5})

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        expected_cls_folds = np.zeros(163, dtype=int)
        for f_idx, (_, val_idx) in enumerate(skf.split(np.zeros(163), y_bin), start=1):
            expected_cls_folds[val_idx] = f_idx
        np.testing.assert_array_equal(df_folds["cls_fold"].to_numpy(dtype=int), expected_cls_folds)

        kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        expected_reg_folds = np.zeros(163, dtype=int)
        for f_idx, (_, val_idx) in enumerate(kf.split(np.zeros(163)), start=1):
            expected_reg_folds[val_idx] = f_idx
        np.testing.assert_array_equal(df_folds["reg_fold"].to_numpy(dtype=int), expected_reg_folds)

    def test_concat_mean_missing_segment_alignment_no_imputation(self) -> None:
        df_folds = pd.read_csv(FUSION_DS_DIR / "canonical_train_folds_163.csv")
        fold_map = dict(zip(df_folds["Participant_ID"].astype(int), df_folds["cls_fold"].astype(int)))

        cases = [
            ("cls__text_concat_mean__train_oof.csv", self.train_pids, 157, [357, 385, 601, 654, 673, 692], True),
            ("cls__text_concat_mean__dev_ref.csv", self.dev_pids, 54, [300, 473], False),
            ("cls__text_concat_mean__dev_asr.csv", self.dev_pids, 54, [473, 670], False),
        ]
        for fname, full_pids, exp_n, exp_missing, has_fold in cases:
            df = pd.read_csv(FROZEN_OUT_DIR / fname)
            self.assertFalse(df.isna().any().any(), f"NaNs in {fname}")
            self.assertEqual(len(df), exp_n, f"Row count mismatch in {fname}")

            pids = df["Participant_ID"].astype(int).tolist()
            self.assertEqual(pids, sorted(pids), f"PIDs not ascending in {fname}")
            missing = sorted(set(full_pids) - set(pids))
            self.assertEqual(missing, exp_missing, f"Missing PIDs mismatch in {fname}")

            # Verify y_true aligns with official labels
            np.testing.assert_array_equal(
                df["y_true"].to_numpy(dtype=np.int64),
                self.splits.labels_df.loc[pids, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64),
            )
            if has_fold:
                expected_folds = [fold_map[p] for p in pids]
                self.assertEqual(df["fold"].astype(int).tolist(), expected_folds)

    def test_classification_frozen_probability_bounds_and_predictions(self) -> None:
        cls_files = sorted(FROZEN_OUT_DIR.glob("cls__*.csv"))
        self.assertGreaterEqual(len(cls_files), 10)

        df_folds = pd.read_csv(FUSION_DS_DIR / "canonical_train_folds_163.csv")
        cls_fold_map = dict(zip(df_folds["Participant_ID"].astype(int), df_folds["cls_fold"].astype(int)))

        for fpath in cls_files:
            df = pd.read_csv(fpath)
            self.assertFalse(df.isna().any().any(), f"NaNs in {fpath.name}")
            pids = df["Participant_ID"].astype(int).tolist()
            self.assertEqual(pids, sorted(pids), f"PIDs not sorted in {fpath.name}")

            y_prob = df["y_prob"].to_numpy(dtype=np.float64)
            y_margin = df["y_margin"].to_numpy(dtype=np.float64)
            self.assertTrue(np.isfinite(y_prob).all(), f"Non-finite y_prob in {fpath.name}")
            self.assertTrue(np.isfinite(y_margin).all(), f"Non-finite y_margin in {fpath.name}")
            self.assertTrue(((y_prob >= 0.0) & (y_prob <= 1.0)).all(), f"y_prob out of [0, 1] in {fpath.name}")

            # Verify thresholded hard predictions match stored thresholds
            np.testing.assert_array_equal(df["y_pred_tau0"].to_numpy(dtype=np.int64), (y_margin >= 0.0).astype(np.int64))
            np.testing.assert_array_equal(
                df["y_pred_cal_margin"].to_numpy(dtype=np.int64),
                (y_margin >= df["tau_margin"].to_numpy(dtype=np.float64)).astype(np.int64),
            )
            np.testing.assert_array_equal(
                df["y_pred_cal_prob"].to_numpy(dtype=np.int64),
                (y_prob >= df["tau_prob"].to_numpy(dtype=np.float64)).astype(np.int64),
            )

            if "__train_oof.csv" in fpath.name:
                self.assertEqual(df["fold"].astype(int).tolist(), [cls_fold_map[p] for p in pids])

    def test_regression_frozen_unclipped_and_residuals(self) -> None:
        reg_files = sorted(FROZEN_OUT_DIR.glob("reg__*.csv"))
        self.assertGreaterEqual(len(reg_files), 10)

        df_folds = pd.read_csv(FUSION_DS_DIR / "canonical_train_folds_163.csv")
        reg_fold_map = dict(zip(df_folds["Participant_ID"].astype(int), df_folds["reg_fold"].astype(int)))

        all_preds: List[np.ndarray] = []
        for fpath in reg_files:
            df = pd.read_csv(fpath)
            self.assertFalse(df.isna().any().any(), f"NaNs in {fpath.name}")
            pids = df["Participant_ID"].astype(int).tolist()
            self.assertEqual(pids, sorted(pids), f"PIDs not sorted in {fpath.name}")

            y_true = df["y_true"].to_numpy(dtype=np.float64)
            y_pred = df["y_pred"].to_numpy(dtype=np.float64)
            self.assertTrue(np.isfinite(y_pred).all(), f"Non-finite y_pred in {fpath.name}")
            all_preds.append(y_pred)

            if "residual" in df.columns:
                np.testing.assert_allclose(df["residual"].to_numpy(dtype=np.float64), y_true - y_pred, atol=1e-5)
            if "__train_oof.csv" in fpath.name:
                self.assertEqual(df["fold"].astype(int).tolist(), [reg_fold_map[p] for p in pids])

        # Confirm regression predictions are unclipped (not forced into [0, 24])
        combined_preds = np.concatenate(all_preds)
        self.assertLess(combined_preds.min(), 0.0, "Expected unclipped predictions < 0.0")
        self.assertGreater(combined_preds.max(), 24.0, "Expected unclipped predictions > 24.0")

    def test_unimodal_freeze_summary_exact_metric_recomputation(self) -> None:
        summary = json.loads((FROZEN_OUT_DIR / "unimodal_freeze_summary.json").read_text(encoding="utf-8"))

        # Classification recomputation (< 1e-6)
        self.assertEqual(len(summary["classification"]), 4)
        for entry in summary["classification"]:
            name = entry["name"]
            df_oof = pd.read_csv(FROZEN_OUT_DIR / f"cls__{name}__train_oof.csv")
            self.assertEqual(len(df_oof), entry["n_train"])
            m_oof = compute_classification_metrics(
                df_oof["y_true"].to_numpy(dtype=np.int64),
                df_oof["y_pred_cal_prob"].to_numpy(dtype=np.int64),
                y_score=df_oof["y_prob"].to_numpy(dtype=np.float64),
            )
            self.assertLess(abs(m_oof.f1 - entry["oof_f1_prob"]), 1e-6)
            self.assertLess(abs(float(m_oof.roc_auc) - entry["oof_roc_auc_prob"]), 1e-6)

            for split_key, suffix in [("dev_ref", "dev_ref"), ("dev_asr", "dev_asr")]:
                if entry[split_key] is None:
                    continue
                df_d = pd.read_csv(FROZEN_OUT_DIR / f"cls__{name}__{suffix}.csv")
                y_d = df_d["y_true"].to_numpy(dtype=np.int64)
                m_d = df_d["y_margin"].to_numpy(dtype=np.float64)
                p_d = df_d["y_prob"].to_numpy(dtype=np.float64)

                met_tau0 = compute_classification_metrics(y_d, df_d["y_pred_tau0"].to_numpy(dtype=np.int64), y_score=m_d)
                met_cal = compute_classification_metrics(y_d, df_d["y_pred_cal_margin"].to_numpy(dtype=np.int64), y_score=m_d)
                met_prob = compute_classification_metrics(y_d, df_d["y_pred_cal_prob"].to_numpy(dtype=np.int64), y_score=p_d)

                rep = entry[split_key]
                self.assertLess(abs(met_tau0.f1 - rep["f1_tau0"]), 1e-6)
                self.assertLess(abs(met_cal.f1 - rep["f1_cal_margin"]), 1e-6)
                self.assertLess(abs(met_prob.f1 - rep["f1_cal_prob"]), 1e-6)
                self.assertLess(abs(float(met_tau0.roc_auc) - rep["roc_auc_margin"]), 1e-6)
                self.assertLess(abs(float(met_prob.roc_auc) - rep["roc_auc_prob"]), 1e-6)

        # Regression recomputation (< 1e-6)
        self.assertEqual(len(summary["regression"]), 4)
        for entry in summary["regression"]:
            name = entry["name"]
            df_oof = pd.read_csv(FROZEN_OUT_DIR / f"reg__{name}__train_oof.csv")
            self.assertEqual(len(df_oof), entry["n_train"])
            m_oof = compute_regression_metrics(
                df_oof["y_true"].to_numpy(dtype=np.float64),
                df_oof["y_pred"].to_numpy(dtype=np.float64),
            )
            self.assertLess(abs(m_oof.ccc - entry["oof_ccc"]), 1e-6)
            self.assertLess(abs(m_oof.rmse - entry["oof_rmse"]), 1e-6)

            for split_key, suffix in [("dev_ref", "dev_ref"), ("dev_asr", "dev_asr")]:
                if entry[split_key] is None:
                    continue
                df_d = pd.read_csv(FROZEN_OUT_DIR / f"reg__{name}__{suffix}.csv")
                m_d = compute_regression_metrics(
                    df_d["y_true"].to_numpy(dtype=np.float64),
                    df_d["y_pred"].to_numpy(dtype=np.float64),
                )
                rep = entry[split_key]
                self.assertLess(abs(m_d.ccc - rep["ccc"]), 1e-6)
                self.assertLess(abs(m_d.rmse - rep["rmse"]), 1e-6)
                self.assertLess(abs(m_d.mae - rep["mae"]), 1e-6)

    def test_stage3_classification_fusion_outputs_when_present(self) -> None:
        metrics_csv = CLS_OUT_DIR / "classification_fusion_metrics.csv"
        if not metrics_csv.exists():
            pytest.skip("Stage 3 classification fusion outputs not yet generated")

        _assert_no_test_pids_in_dir(CLS_OUT_DIR, self.test_pids)

        df_m = pd.read_csv(metrics_csv)
        self.assertGreater(len(df_m), 0, "classification_fusion_metrics.csv is empty")

        pred_dir = CLS_OUT_DIR / "predictions"
        self.assertTrue(pred_dir.exists(), "Missing classification/predictions/ directory")
        pred_files = sorted(pred_dir.glob("*.csv"))
        self.assertGreater(len(pred_files), 0, "No prediction CSVs in classification/predictions/")

        for pfile in pred_files:
            df_p = pd.read_csv(pfile)
            self.assertFalse(df_p.isna().any().any(), f"NaNs in {pfile.name}")
            pids = df_p["Participant_ID"].astype(int).tolist()
            self.assertEqual(pids, sorted(pids), f"PIDs not ascending in {pfile.name}")
            self.assertTrue(set(pids).isdisjoint(self.test_pids), f"Test PIDs in {pfile.name}")

            for prob_col in [c for c in df_p.columns if "prob" in c.lower()]:
                vals = df_p[prob_col].to_numpy(dtype=np.float64)
                self.assertTrue(np.isfinite(vals).all(), f"Non-finite {prob_col} in {pfile.name}")
                self.assertTrue(((vals >= 0.0) & (vals <= 1.0)).all(), f"{prob_col} out of [0, 1] in {pfile.name}")

            # Recompute metrics if y_true + y_pred are present and match row in classification_fusion_metrics.csv
            if "y_true" in df_p.columns and "y_pred" in df_p.columns:
                score_col = next((c for c in ["y_prob", "y_score", "prob", "score"] if c in df_p.columns), None)
                y_score = df_p[score_col].to_numpy(dtype=np.float64) if score_col else None
                recomp = compute_classification_metrics(
                    df_p["y_true"].to_numpy(dtype=np.int64),
                    df_p["y_pred"].to_numpy(dtype=np.int64),
                    y_score=y_score,
                )
                self.assertGreaterEqual(recomp.f1, 0.0)
                self.assertLessEqual(recomp.f1, 1.0)

                # If pred_file or stem matches a row in df_m, verify < 1e-6 consistency
                if "pred_file" in df_m.columns:
                    matched = df_m[df_m["pred_file"].astype(str).str.contains(pfile.name, regex=False)]
                    for _, row in matched.iterrows():
                        if "f1" in row and pd.notna(row["f1"]):
                            self.assertLess(abs(recomp.f1 - float(row["f1"])), 1e-6)
                        if "roc_auc" in row and pd.notna(row["roc_auc"]) and recomp.roc_auc is not None:
                            self.assertLess(abs(float(recomp.roc_auc) - float(row["roc_auc"])), 1e-6)

    def test_stage3_regression_fusion_outputs_when_present(self) -> None:
        metrics_csv = REG_OUT_DIR / "regression_fusion_metrics.csv"
        if not metrics_csv.exists():
            pytest.skip("Stage 3 regression fusion outputs not yet generated")

        _assert_no_test_pids_in_dir(REG_OUT_DIR, self.test_pids)

        df_m = pd.read_csv(metrics_csv)
        self.assertGreater(len(df_m), 0, "regression_fusion_metrics.csv is empty")

        pred_dir = REG_OUT_DIR / "predictions"
        self.assertTrue(pred_dir.exists(), "Missing regression/predictions/ directory")
        pred_files = sorted(pred_dir.glob("*.csv"))
        self.assertGreater(len(pred_files), 0, "No prediction CSVs in regression/predictions/")

        for pfile in pred_files:
            df_p = pd.read_csv(pfile)
            self.assertFalse(df_p.isna().any().any(), f"NaNs in {pfile.name}")
            pids = df_p["Participant_ID"].astype(int).tolist()
            self.assertEqual(pids, sorted(pids), f"PIDs not ascending in {pfile.name}")
            self.assertTrue(set(pids).isdisjoint(self.test_pids), f"Test PIDs in {pfile.name}")

            if "y_true" in df_p.columns and "y_pred" in df_p.columns:
                y_true = df_p["y_true"].to_numpy(dtype=np.float64)
                y_pred = df_p["y_pred"].to_numpy(dtype=np.float64)
                self.assertTrue(np.isfinite(y_pred).all(), f"Non-finite y_pred in {pfile.name}")

                recomp = compute_regression_metrics(y_true, y_pred)
                self.assertTrue(np.isfinite(recomp.ccc))
                self.assertTrue(np.isfinite(recomp.rmse))
                self.assertTrue(np.isfinite(recomp.mae))

                if "pred_file" in df_m.columns:
                    matched = df_m[df_m["pred_file"].astype(str).str.contains(pfile.name, regex=False)]
                    for _, row in matched.iterrows():
                        if "ccc" in row and pd.notna(row["ccc"]):
                            self.assertLess(abs(recomp.ccc - float(row["ccc"])), 1e-6)
                        if "rmse" in row and pd.notna(row["rmse"]):
                            self.assertLess(abs(recomp.rmse - float(row["rmse"])), 1e-6)
                        if "mae" in row and pd.notna(row["mae"]):
                            self.assertLess(abs(recomp.mae - float(row["mae"])), 1e-6)


if __name__ == "__main__":
    unittest.main()
