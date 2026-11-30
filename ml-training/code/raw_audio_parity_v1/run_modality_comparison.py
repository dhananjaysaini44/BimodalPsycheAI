"""
Phase 21 Step 3B: Controlled Train/Dev Acoustic Modality Comparison Benchmark.

Compares three raw-extracted mean_std feature sets on identical Phase 9 folds:
  1. raw_mfcc_librosa (78-d)
  2. raw_egemaps_opensmile (46-d)
  3. raw_combined_mfcc_egemaps (124-d)

Tasks:
- Binary Classification (PHQ_Binary >= 10): LinearSVC (default tau=0.0 & Train-OOF-calibrated tau*)
- Continuous Regression (PHQ_Score, unclipped): Ridge(alpha=1.0) & XGBRegressor

Includes 95% participant-level bootstrap CIs on Dev (B=1,000, seed=42) and
side-by-side reference comparison against Phase 9 precomputed baselines.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import KFold, StratifiedKFold

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import DATASET_DIR, OUTPUTS_DIR, RANDOM_SEED, TARGET_CLASSIFICATION, TARGET_REGRESSION
from data.split_loader import load_official_splits
from models.classification_models import extract_continuous_scores, get_classifier
from models.regression_models import get_regressor
from utils.metrics import compute_classification_metrics, compute_regression_metrics

RAW_DS_DIR = DATASET_DIR / "raw_audio_parity_v1"
OUT_DIR = OUTPUTS_DIR / "raw_audio_parity_v1"
PRED_DIR = OUT_DIR / "predictions"
SUMMARY_DIR = OUT_DIR / "summaries"
PRED_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_SETS = [
    ("raw_mfcc_librosa", "raw_mfcc__mean_std.csv"),
    ("raw_egemaps_opensmile", "raw_egemaps__mean_std.csv"),
    ("raw_combined_mfcc_egemaps", "raw_combined__mean_std.csv"),
]

N_SPLITS = 5
BOOTSTRAP_B = 1000


def calibrate_threshold_oof(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Finds the threshold tau* maximizing Train OOF F1-score (never touches Dev)."""
    candidates = np.unique(np.quantile(y_score, np.linspace(0.05, 0.95, 91)))
    best_tau = 0.0
    best_f1 = -1.0
    for tau in candidates:
        y_pred = (y_score >= tau).astype(np.int64)
        m = compute_classification_metrics(y_true, y_pred, y_score=y_score)
        if m.f1 > best_f1:
            best_f1 = m.f1
            best_tau = float(tau)
    return best_tau


def bootstrap_classification_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = RANDOM_SEED,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1s, bals, aucs = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        ys = y_score[idx]
        if len(np.unique(yt)) < 2:
            continue
        m = compute_classification_metrics(yt, yp, y_score=ys)
        f1s.append(m.f1)
        bals.append(m.balanced_accuracy)
        if m.roc_auc is not None:
            aucs.append(m.roc_auc)
    return {
        "f1": (float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))),
        "bal_acc": (float(np.percentile(bals, 2.5)), float(np.percentile(bals, 97.5))),
        "roc_auc": (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))),
    }


def bootstrap_regression_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = RANDOM_SEED,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    cccs, rmses, maes = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        m = compute_regression_metrics(y_true[idx], y_pred[idx])
        cccs.append(m.ccc)
        rmses.append(m.rmse)
        maes.append(m.mae)
    return {
        "ccc": (float(np.percentile(cccs, 2.5)), float(np.percentile(cccs, 97.5))),
        "rmse": (float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))),
        "mae": (float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))),
    }


def load_train_dev(csv_name: str, test_set: set) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    df = pd.read_csv(RAW_DS_DIR / csv_name)
    assert set(df["Participant_ID"]).isdisjoint(test_set), f"Test leakage in {csv_name}!"
    feat_cols = list(df.columns[4:])
    df_tr = df[df["split"] == "train"].sort_values("Participant_ID").reset_index(drop=True)
    df_dv = df[df["split"] == "dev"].sort_values("Participant_ID").reset_index(drop=True)
    assert len(df_tr) == 163 and len(df_dv) == 56
    return df_tr, df_dv, feat_cols


def run_classification(test_set: set) -> pd.DataFrame:
    rows = []
    # Reference fold split (identical to Phase 9)
    df_tr0, _, _ = load_train_dev(FEATURE_SETS[0][1], test_set)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    folds = list(skf.split(np.zeros(len(df_tr0)), df_tr0[TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)))

    for rep_name, csv_name in FEATURE_SETS:
        df_tr, df_dv, feat_cols = load_train_dev(csv_name, test_set)
        X_tr = df_tr[feat_cols].to_numpy(dtype=np.float32)
        y_tr = df_tr[TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
        pids_tr = df_tr["Participant_ID"].to_numpy(dtype=np.int64)

        X_dv = df_dv[feat_cols].to_numpy(dtype=np.float32)
        y_dv = df_dv[TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
        pids_dv = df_dv["Participant_ID"].to_numpy(dtype=np.int64)

        oof_scores = np.zeros(len(y_tr), dtype=np.float64)
        oof_preds_tau0 = np.zeros(len(y_tr), dtype=np.int64)
        oof_folds = np.zeros(len(y_tr), dtype=int)

        for f_idx, (tr_idx, val_idx) in enumerate(folds, start=1):
            pipe = get_classifier("linear_svc")
            pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
            oof_preds_tau0[val_idx] = pipe.predict(X_tr[val_idx])
            oof_scores[val_idx] = extract_continuous_scores(pipe, X_tr[val_idx])
            oof_folds[val_idx] = f_idx

        tau_star = calibrate_threshold_oof(y_tr, oof_scores)
        oof_preds_cal = (oof_scores >= tau_star).astype(np.int64)

        # Full Train refit -> Dev
        full_pipe = get_classifier("linear_svc")
        full_pipe.fit(X_tr, y_tr)
        dev_preds_tau0 = full_pipe.predict(X_dv)
        dev_scores = extract_continuous_scores(full_pipe, X_dv)
        dev_preds_cal = (dev_scores >= tau_star).astype(np.int64)

        # Save prediction CSVs
        pd.DataFrame({
            "Participant_ID": pids_tr,
            "fold": oof_folds,
            "y_true": y_tr,
            "y_score": oof_scores,
            "y_pred_tau0": oof_preds_tau0,
            "y_pred_cal": oof_preds_cal,
            "calibrated_tau": tau_star,
        }).to_csv(PRED_DIR / f"{rep_name}__linear_svc__train_oof.csv", index=False)

        pd.DataFrame({
            "Participant_ID": pids_dv,
            "y_true": y_dv,
            "y_score": dev_scores,
            "y_pred_tau0": dev_preds_tau0,
            "y_pred_cal": dev_preds_cal,
            "calibrated_tau": tau_star,
        }).to_csv(PRED_DIR / f"{rep_name}__linear_svc__dev.csv", index=False)

        for mode, yp_oof, yp_dv, tau_val in [
            ("default_tau0", oof_preds_tau0, dev_preds_tau0, 0.0),
            ("oof_calibrated", oof_preds_cal, dev_preds_cal, tau_star),
        ]:
            m_oof = compute_classification_metrics(y_tr, yp_oof, y_score=oof_scores)
            m_dv = compute_classification_metrics(y_dv, yp_dv, y_score=dev_scores)
            cis = bootstrap_classification_ci(y_dv, yp_dv, dev_scores)
            rows.append({
                "representation": rep_name,
                "model": "linear_svc",
                "feature_dim": len(feat_cols),
                "threshold_mode": mode,
                "tau": tau_val,
                "oof_f1": m_oof.f1,
                "oof_balanced_accuracy": m_oof.balanced_accuracy,
                "oof_roc_auc": m_oof.roc_auc,
                "dev_f1": m_dv.f1,
                "dev_f1_ci95_low": cis["f1"][0],
                "dev_f1_ci95_high": cis["f1"][1],
                "dev_balanced_accuracy": m_dv.balanced_accuracy,
                "dev_bal_acc_ci95_low": cis["bal_acc"][0],
                "dev_bal_acc_ci95_high": cis["bal_acc"][1],
                "dev_roc_auc": m_dv.roc_auc,
                "dev_roc_auc_ci95_low": cis["roc_auc"][0],
                "dev_roc_auc_ci95_high": cis["roc_auc"][1],
                "dev_precision": m_dv.precision,
                "dev_recall": m_dv.recall,
                "dev_accuracy": m_dv.accuracy,
                "dev_tn": m_dv.tn,
                "dev_fp": m_dv.fp,
                "dev_fn": m_dv.fn,
                "dev_tp": m_dv.tp,
            })

    df_cls = pd.DataFrame(rows)
    df_cls.to_csv(SUMMARY_DIR / "classification_summary.csv", index=False)
    return df_cls


def run_regression(test_set: set) -> pd.DataFrame:
    rows = []
    df_tr0, _, _ = load_train_dev(FEATURE_SETS[0][1], test_set)
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    folds = list(kf.split(np.zeros(len(df_tr0))))

    for rep_name, csv_name in FEATURE_SETS:
        df_tr, df_dv, feat_cols = load_train_dev(csv_name, test_set)
        X_tr = df_tr[feat_cols].to_numpy(dtype=np.float32)
        y_tr = df_tr[TARGET_REGRESSION].to_numpy(dtype=np.float32)
        pids_tr = df_tr["Participant_ID"].to_numpy(dtype=np.int64)

        X_dv = df_dv[feat_cols].to_numpy(dtype=np.float32)
        y_dv = df_dv[TARGET_REGRESSION].to_numpy(dtype=np.float32)
        pids_dv = df_dv["Participant_ID"].to_numpy(dtype=np.int64)

        for model_name in ["ridge", "xgboost"]:
            oof_preds = np.zeros(len(y_tr), dtype=np.float64)
            oof_folds = np.zeros(len(y_tr), dtype=int)

            for f_idx, (tr_idx, val_idx) in enumerate(folds, start=1):
                pipe = get_regressor(model_name)
                pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
                oof_preds[val_idx] = pipe.predict(X_tr[val_idx])
                oof_folds[val_idx] = f_idx

            full_pipe = get_regressor(model_name)
            full_pipe.fit(X_tr, y_tr)
            dev_preds = full_pipe.predict(X_dv)

            pd.DataFrame({
                "Participant_ID": pids_tr,
                "fold": oof_folds,
                "y_true": y_tr,
                "y_pred": oof_preds,
            }).to_csv(PRED_DIR / f"{rep_name}__{model_name}__train_oof.csv", index=False)

            pd.DataFrame({
                "Participant_ID": pids_dv,
                "y_true": y_dv,
                "y_pred": dev_preds,
                "residual": y_dv - dev_preds,
            }).to_csv(PRED_DIR / f"{rep_name}__{model_name}__dev.csv", index=False)

            m_oof = compute_regression_metrics(y_tr, oof_preds)
            m_dv = compute_regression_metrics(y_dv, dev_preds)
            r_oof = float(pearsonr(y_tr, oof_preds)[0])
            r_dv = float(pearsonr(y_dv, dev_preds)[0])
            cis = bootstrap_regression_ci(y_dv, dev_preds)

            rows.append({
                "representation": rep_name,
                "model": model_name,
                "feature_dim": len(feat_cols),
                "oof_ccc": m_oof.ccc,
                "oof_rmse": m_oof.rmse,
                "oof_mae": m_oof.mae,
                "oof_r2": m_oof.r2,
                "oof_pearson_r": r_oof,
                "dev_ccc": m_dv.ccc,
                "dev_ccc_ci95_low": cis["ccc"][0],
                "dev_ccc_ci95_high": cis["ccc"][1],
                "dev_rmse": m_dv.rmse,
                "dev_rmse_ci95_low": cis["rmse"][0],
                "dev_rmse_ci95_high": cis["rmse"][1],
                "dev_mae": m_dv.mae,
                "dev_mae_ci95_low": cis["mae"][0],
                "dev_mae_ci95_high": cis["mae"][1],
                "dev_r2": m_dv.r2,
                "dev_pearson_r": r_dv,
            })

    df_reg = pd.DataFrame(rows)
    df_reg.to_csv(SUMMARY_DIR / "regression_summary.csv", index=False)
    return df_reg


def build_phase9_comparison(df_cls: pd.DataFrame, df_reg: pd.DataFrame) -> None:
    p9_path = OUTPUTS_DIR / "classical_controlled" / "summaries" / "master_comparison.csv"
    df_p9 = pd.read_csv(p9_path)

    comp_rows = []
    # Phase 9 classification references (tau=0)
    for rep in ["raw_mfcc", "raw_egemaps"]:
        sub = df_p9[(df_p9["representation"] == rep) & (df_p9["benchmark_task"] == "classification")]
        if not sub.empty:
            r = sub.iloc[0]
            comp_rows.append({
                "source": "Phase 9 (Precomputed OpenSMILE 2.3.0)",
                "task": "classification",
                "representation": rep,
                "model": r["model"],
                "feature_dim": int(r["feature_dim"]),
                "oof_primary": float(r["oof_f1"]),
                "dev_primary": float(r["dev_f1"]),
                "dev_secondary": float(r["dev_roc_auc"]),
                "primary_name": "F1",
                "secondary_name": "ROC-AUC",
            })
    # Phase 21 classification (tau=0)
    for _, r in df_cls[df_cls["threshold_mode"] == "default_tau0"].iterrows():
        comp_rows.append({
            "source": "Phase 21 (Raw WAV Extracted)",
            "task": "classification",
            "representation": r["representation"],
            "model": r["model"],
            "feature_dim": int(r["feature_dim"]),
            "oof_primary": float(r["oof_f1"]),
            "dev_primary": float(r["dev_f1"]),
            "dev_secondary": float(r["dev_roc_auc"]),
            "primary_name": "F1",
            "secondary_name": "ROC-AUC",
        })

    # Phase 9 regression references (Ridge)
    for rep in ["raw_mfcc", "raw_egemaps"]:
        sub = df_p9[(df_p9["representation"] == rep) & (df_p9["benchmark_task"] == "regression") & (df_p9["model"] == "ridge")]
        if not sub.empty:
            r = sub.iloc[0]
            comp_rows.append({
                "source": "Phase 9 (Precomputed OpenSMILE 2.3.0)",
                "task": "regression",
                "representation": rep,
                "model": r["model"],
                "feature_dim": int(r["feature_dim"]),
                "oof_primary": float(r["oof_ccc"]),
                "dev_primary": float(r["dev_ccc"]),
                "dev_secondary": float(r["dev_rmse"]),
                "primary_name": "CCC",
                "secondary_name": "RMSE",
            })
    # Phase 21 regression (Ridge)
    for _, r in df_reg[df_reg["model"] == "ridge"].iterrows():
        comp_rows.append({
            "source": "Phase 21 (Raw WAV Extracted)",
            "task": "regression",
            "representation": r["representation"],
            "model": r["model"],
            "feature_dim": int(r["feature_dim"]),
            "oof_primary": float(r["oof_ccc"]),
            "dev_primary": float(r["dev_ccc"]),
            "dev_secondary": float(r["dev_rmse"]),
            "primary_name": "CCC",
            "secondary_name": "RMSE",
        })

    pd.DataFrame(comp_rows).to_csv(SUMMARY_DIR / "phase9_vs_phase21_comparison.csv", index=False)


def main() -> None:
    splits = load_official_splits()
    test_set = set(splits.test_pids)

    print("Running Phase 21 Classification Benchmark...", flush=True)
    df_cls = run_classification(test_set)
    print(df_cls[["representation", "threshold_mode", "oof_f1", "dev_f1", "dev_balanced_accuracy", "dev_roc_auc"]].to_string(index=False))

    print("\nRunning Phase 21 Regression Benchmark...", flush=True)
    df_reg = run_regression(test_set)
    print(df_reg[["representation", "model", "oof_ccc", "dev_ccc", "dev_rmse", "dev_mae", "dev_pearson_r"]].to_string(index=False))

    build_phase9_comparison(df_cls, df_reg)
    print(f"\nAll benchmark summaries and predictions saved under {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
