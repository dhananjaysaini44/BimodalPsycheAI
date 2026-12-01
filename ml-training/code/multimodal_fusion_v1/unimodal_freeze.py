"""
Phase 23 Stage 2: Unimodal Freeze & Canonical Train OOF / Dev Prediction Generation.

Freezes all audio (Phase 21) and text (Phase 18B Ref + Phase 22 ASR) candidates on
identical deterministic seed-42 5-fold CV splits, fits in-fold StandardScaler and
Platt sigmoid probability calibration strictly inside each Train fold, and saves
canonical, row-aligned OOF and Dev tables for Stage 3 fusion subagents.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBRegressor

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import DATASET_DIR, OUTPUTS_DIR, RANDOM_SEED, TARGET_CLASSIFICATION, TARGET_REGRESSION
from data.split_loader import load_official_splits
from utils.metrics import compute_classification_metrics, compute_regression_metrics

FUSION_DS_DIR = DATASET_DIR / "multimodal_fusion_v1"
FROZEN_OUT_DIR = OUTPUTS_DIR / "multimodal_fusion_v1" / "unimodal_frozen"
FUSION_DS_DIR.mkdir(parents=True, exist_ok=True)
FROZEN_OUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_DIR = DATASET_DIR / "raw_audio_parity_v1"
TEXT_REF_DIR = DATASET_DIR / "text_distilbert_v1" / "features"
TEXT_ASR_DIR = DATASET_DIR / "asr_eval_v1" / "distilbert_features" / "dev"


def calibrate_threshold_oof(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Finds threshold maximizing Train OOF F1 (never touches Dev)."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 181)))
    best_tau = float(np.median(scores))
    best_f1 = -1.0
    for tau in candidates:
        m = compute_classification_metrics(y_true, (scores >= tau).astype(np.int64), y_score=scores)
        if m.f1 > best_f1:
            best_f1 = m.f1
            best_tau = float(tau)
    return best_tau


def load_text_split(rep: str, split: str, source: str = "ref") -> Tuple[np.ndarray, np.ndarray]:
    base = TEXT_REF_DIR / split if source == "ref" else TEXT_ASR_DIR
    X = np.load(base / f"{rep}.npy").astype(np.float32)
    pids = pd.read_csv(base / f"{rep}__pids.csv")["Participant_ID"].to_numpy(dtype=np.int64)
    assert np.array_equal(pids, np.sort(pids)), f"PIDs not sorted in {base}/{rep}"
    assert np.isfinite(X).all()
    return pids, X


def run_frozen_classifier(
    name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    pids_tr: np.ndarray,
    X_dv_ref: np.ndarray,
    pids_dv_ref: np.ndarray,
    y_dv_ref: np.ndarray,
    X_dv_asr: np.ndarray | None,
    pids_dv_asr: np.ndarray | None,
    y_dv_asr: np.ndarray | None,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    C: float,
    class_weight: str | None,
) -> Dict[str, object]:
    n_tr = len(y_tr)
    oof_margin = np.zeros(n_tr, dtype=np.float64)
    oof_prob = np.zeros(n_tr, dtype=np.float64)
    oof_fold = np.zeros(n_tr, dtype=int)

    for f_idx, (tr_idx, val_idx) in enumerate(folds, start=1):
        # Raw LinearSVC for decision_function margins
        svc_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(C=C, class_weight=class_weight, random_state=RANDOM_SEED, dual="auto", max_iter=5000)),
        ])
        svc_pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof_margin[val_idx] = svc_pipe.decision_function(X_tr[val_idx])

        # In-fold Platt sigmoid probability calibration (cv=3 inside outer Train fold)
        platt_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("cal", CalibratedClassifierCV(
                estimator=LinearSVC(C=C, class_weight=class_weight, random_state=RANDOM_SEED, dual="auto", max_iter=5000),
                method="sigmoid",
                cv=3,
            )),
        ])
        platt_pipe.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof_prob[val_idx] = platt_pipe.predict_proba(X_tr[val_idx])[:, 1]
        oof_fold[val_idx] = f_idx

    tau_margin = calibrate_threshold_oof(y_tr, oof_margin)
    tau_prob = calibrate_threshold_oof(y_tr, oof_prob)

    # Full Train refit -> Dev
    full_svc = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(C=C, class_weight=class_weight, random_state=RANDOM_SEED, dual="auto", max_iter=5000)),
    ])
    full_svc.fit(X_tr, y_tr)

    full_platt = Pipeline([
        ("scaler", StandardScaler()),
        ("cal", CalibratedClassifierCV(
            estimator=LinearSVC(C=C, class_weight=class_weight, random_state=RANDOM_SEED, dual="auto", max_iter=5000),
            method="sigmoid",
            cv=3,
        )),
    ])
    full_platt.fit(X_tr, y_tr)

    pd.DataFrame({
        "Participant_ID": pids_tr,
        "fold": oof_fold,
        "y_true": y_tr,
        "y_margin": oof_margin,
        "y_prob": oof_prob,
        "y_pred_tau0": (oof_margin >= 0.0).astype(np.int64),
        "y_pred_cal_margin": (oof_margin >= tau_margin).astype(np.int64),
        "y_pred_cal_prob": (oof_prob >= tau_prob).astype(np.int64),
        "tau_margin": tau_margin,
        "tau_prob": tau_prob,
    }).to_csv(FROZEN_OUT_DIR / f"cls__{name}__train_oof.csv", index=False)

    def _eval_dev(X_d: np.ndarray, pids_d: np.ndarray, y_d: np.ndarray, suffix: str) -> Dict[str, float]:
        m_d = full_svc.decision_function(X_d)
        p_d = full_platt.predict_proba(X_d)[:, 1]
        pd.DataFrame({
            "Participant_ID": pids_d,
            "y_true": y_d,
            "y_margin": m_d,
            "y_prob": p_d,
            "y_pred_tau0": (m_d >= 0.0).astype(np.int64),
            "y_pred_cal_margin": (m_d >= tau_margin).astype(np.int64),
            "y_pred_cal_prob": (p_d >= tau_prob).astype(np.int64),
            "tau_margin": tau_margin,
            "tau_prob": tau_prob,
        }).to_csv(FROZEN_OUT_DIR / f"cls__{name}__{suffix}.csv", index=False)
        met_tau0 = compute_classification_metrics(y_d, (m_d >= 0.0).astype(np.int64), y_score=m_d)
        met_cal = compute_classification_metrics(y_d, (m_d >= tau_margin).astype(np.int64), y_score=m_d)
        met_prob = compute_classification_metrics(y_d, (p_d >= tau_prob).astype(np.int64), y_score=p_d)
        return {
            "f1_tau0": met_tau0.f1,
            "f1_cal_margin": met_cal.f1,
            "f1_cal_prob": met_prob.f1,
            "roc_auc_margin": float(met_tau0.roc_auc),
            "roc_auc_prob": float(met_prob.roc_auc),
        }

    res_ref = _eval_dev(X_dv_ref, pids_dv_ref, y_dv_ref, "dev_ref")
    res_asr = _eval_dev(X_dv_asr, pids_dv_asr, y_dv_asr, "dev_asr") if X_dv_asr is not None else None
    m_oof = compute_classification_metrics(y_tr, (oof_prob >= tau_prob).astype(np.int64), y_score=oof_prob)
    return {
        "name": name,
        "n_train": n_tr,
        "oof_f1_prob": m_oof.f1,
        "oof_roc_auc_prob": float(m_oof.roc_auc),
        "tau_margin": tau_margin,
        "tau_prob": tau_prob,
        "dev_ref": res_ref,
        "dev_asr": res_asr,
    }


def run_frozen_regressor(
    name: str,
    model_kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    pids_tr: np.ndarray,
    X_dv_ref: np.ndarray,
    pids_dv_ref: np.ndarray,
    y_dv_ref: np.ndarray,
    X_dv_asr: np.ndarray | None,
    pids_dv_asr: np.ndarray | None,
    y_dv_asr: np.ndarray | None,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    alpha: float = 1.0,
) -> Dict[str, object]:
    def _make_est():
        if model_kind == "ridge":
            return Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=alpha))])
        if model_kind == "xgboost":
            return XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=RANDOM_SEED, n_jobs=-1)
        raise ValueError(model_kind)

    n_tr = len(y_tr)
    oof_pred = np.zeros(n_tr, dtype=np.float64)
    oof_fold = np.zeros(n_tr, dtype=int)

    for f_idx, (tr_idx, val_idx) in enumerate(folds, start=1):
        est = _make_est()
        est.fit(X_tr[tr_idx], y_tr[tr_idx])
        oof_pred[val_idx] = est.predict(X_tr[val_idx])
        oof_fold[val_idx] = f_idx

    full_est = _make_est()
    full_est.fit(X_tr, y_tr)

    pd.DataFrame({
        "Participant_ID": pids_tr,
        "fold": oof_fold,
        "y_true": y_tr,
        "y_pred": oof_pred,
    }).to_csv(FROZEN_OUT_DIR / f"reg__{name}__train_oof.csv", index=False)

    def _eval_dev(X_d: np.ndarray, pids_d: np.ndarray, y_d: np.ndarray, suffix: str) -> Dict[str, float]:
        p_d = full_est.predict(X_d)
        pd.DataFrame({
            "Participant_ID": pids_d,
            "y_true": y_d,
            "y_pred": p_d,
            "residual": y_d - p_d,
        }).to_csv(FROZEN_OUT_DIR / f"reg__{name}__{suffix}.csv", index=False)
        met = compute_regression_metrics(y_d, p_d)
        return {"ccc": met.ccc, "rmse": met.rmse, "mae": met.mae}

    res_ref = _eval_dev(X_dv_ref, pids_dv_ref, y_dv_ref, "dev_ref")
    res_asr = _eval_dev(X_dv_asr, pids_dv_asr, y_dv_asr, "dev_asr") if X_dv_asr is not None else None
    met_oof = compute_regression_metrics(y_tr, oof_pred)
    return {
        "name": name,
        "n_train": n_tr,
        "oof_ccc": met_oof.ccc,
        "oof_rmse": met_oof.rmse,
        "dev_ref": res_ref,
        "dev_asr": res_asr,
    }


def main() -> None:
    splits = load_official_splits()
    test_set = set(splits.test_pids)
    labels = splits.labels_df

    # Load Phase 21 Audio datasets (Train N=163, Dev N=56)
    df_comb = pd.read_csv(AUDIO_DIR / "raw_combined__mean_std.csv")
    df_mfcc = pd.read_csv(AUDIO_DIR / "raw_mfcc__mean_std.csv")
    df_eg = pd.read_csv(AUDIO_DIR / "raw_egemaps__mean_std.csv")
    for df in [df_comb, df_mfcc, df_eg]:
        assert set(df["Participant_ID"]).isdisjoint(test_set)

    def _split_audio(df: pd.DataFrame):
        tr = df[df["split"] == "train"].sort_values("Participant_ID").reset_index(drop=True)
        dv = df[df["split"] == "dev"].sort_values("Participant_ID").reset_index(drop=True)
        return (
            tr["Participant_ID"].to_numpy(dtype=np.int64),
            tr.iloc[:, 4:].to_numpy(dtype=np.float32),
            tr[TARGET_CLASSIFICATION].to_numpy(dtype=np.int64),
            tr[TARGET_REGRESSION].to_numpy(dtype=np.float32),
            dv["Participant_ID"].to_numpy(dtype=np.int64),
            dv.iloc[:, 4:].to_numpy(dtype=np.float32),
            dv[TARGET_CLASSIFICATION].to_numpy(dtype=np.int64),
            dv[TARGET_REGRESSION].to_numpy(dtype=np.float32),
        )

    p_tr_a, X_tr_comb, y_tr_b, y_tr_s, p_dv_a, X_dv_comb, y_dv_b, y_dv_s = _split_audio(df_comb)
    _, X_tr_mfcc, _, _, _, X_dv_mfcc, _, _ = _split_audio(df_mfcc)
    _, X_tr_eg, _, _, _, X_dv_eg, _, _ = _split_audio(df_eg)

    # Canonical seed-42 folds on N=163
    skf_163 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    folds_cls_163 = list(skf_163.split(np.zeros(163), y_tr_b))
    kf_163 = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    folds_reg_163 = list(kf_163.split(np.zeros(163)))

    # Save canonical fold assignments for Stage 3 subagents
    fold_rows = []
    for f_idx, (_, val_idx) in enumerate(folds_cls_163, start=1):
        for pid in p_tr_a[val_idx]:
            fold_rows.append({"Participant_ID": int(pid), "cls_fold": f_idx})
    df_folds = pd.DataFrame(fold_rows).sort_values("Participant_ID").reset_index(drop=True)
    reg_fold_map = {}
    for f_idx, (_, val_idx) in enumerate(folds_reg_163, start=1):
        for pid in p_tr_a[val_idx]:
            reg_fold_map[int(pid)] = f_idx
    df_folds["reg_fold"] = df_folds["Participant_ID"].map(reg_fold_map)
    df_folds.to_csv(FUSION_DS_DIR / "canonical_train_folds_163.csv", index=False)

    # Save aligned audio matrices in dataset/multimodal_fusion_v1/
    np.save(FUSION_DS_DIR / "audio_combined_train.npy", X_tr_comb)
    np.save(FUSION_DS_DIR / "audio_combined_dev.npy", X_dv_comb)
    np.save(FUSION_DS_DIR / "audio_mfcc_train.npy", X_tr_mfcc)
    np.save(FUSION_DS_DIR / "audio_mfcc_dev.npy", X_dv_mfcc)
    np.save(FUSION_DS_DIR / "audio_egemaps_train.npy", X_tr_eg)
    np.save(FUSION_DS_DIR / "audio_egemaps_dev.npy", X_dv_eg)
    pd.DataFrame({"Participant_ID": p_tr_a, "PHQ_Binary": y_tr_b, "PHQ_Score": y_tr_s}).to_csv(FUSION_DS_DIR / "train_labels_163.csv", index=False)
    pd.DataFrame({"Participant_ID": p_dv_a, "PHQ_Binary": y_dv_b, "PHQ_Score": y_dv_s}).to_csv(FUSION_DS_DIR / "dev_labels_56.csv", index=False)

    summary = {"classification": [], "regression": []}

    # 1. Audio Classification
    summary["classification"].append(run_frozen_classifier(
        "audio_combined_124", X_tr_comb, y_tr_b, p_tr_a, X_dv_comb, p_dv_a, y_dv_b, None, None, None, folds_cls_163, C=1.0, class_weight=None
    ))
    summary["classification"].append(run_frozen_classifier(
        "audio_mfcc_78", X_tr_mfcc, y_tr_b, p_tr_a, X_dv_mfcc, p_dv_a, y_dv_b, None, None, None, folds_cls_163, C=1.0, class_weight=None
    ))

    # 2. Text Classification (whole__median N=163/56; concat__mean N=157/54/54)
    p_tr_wm, X_tr_wm = load_text_split("whole__median", "train", "ref")
    p_dv_wm_r, X_dv_wm_r = load_text_split("whole__median", "dev", "ref")
    p_dv_wm_a, X_dv_wm_a = load_text_split("whole__median", "dev", "asr")
    assert np.array_equal(p_tr_wm, p_tr_a) and np.array_equal(p_dv_wm_r, p_dv_a) and np.array_equal(p_dv_wm_a, p_dv_a)
    summary["classification"].append(run_frozen_classifier(
        "text_whole_median", X_tr_wm, y_tr_b, p_tr_wm, X_dv_wm_r, p_dv_wm_r, y_dv_b, X_dv_wm_a, p_dv_wm_a, y_dv_b, folds_cls_163, C=0.001, class_weight=None
    ))

    p_tr_cm, X_tr_cm = load_text_split("concat__mean", "train", "ref")
    p_dv_cm_r, X_dv_cm_r = load_text_split("concat__mean", "dev", "ref")
    p_dv_cm_a, X_dv_cm_a = load_text_split("concat__mean", "dev", "asr")
    y_tr_cm = labels.loc[p_tr_cm, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
    y_dv_cm_r = labels.loc[p_dv_cm_r, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
    y_dv_cm_a = labels.loc[p_dv_cm_a, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
    # Build canonical N=157 folds preserving exact participant fold membership from 163
    fold_map_163 = dict(zip(df_folds["Participant_ID"], df_folds["cls_fold"]))
    folds_cls_157 = []
    cm_folds_arr = np.array([fold_map_163[int(p)] for p in p_tr_cm])
    for f_idx in range(1, 6):
        folds_cls_157.append((np.where(cm_folds_arr != f_idx)[0], np.where(cm_folds_arr == f_idx)[0]))
    summary["classification"].append(run_frozen_classifier(
        "text_concat_mean", X_tr_cm, y_tr_cm, p_tr_cm, X_dv_cm_r, p_dv_cm_r, y_dv_cm_r, X_dv_cm_a, p_dv_cm_a, y_dv_cm_a, folds_cls_157, C=0.001, class_weight="balanced"
    ))

    # 3. Audio Regression
    summary["regression"].append(run_frozen_regressor(
        "audio_combined_ridge", "ridge", X_tr_comb, y_tr_s, p_tr_a, X_dv_comb, p_dv_a, y_dv_s, None, None, None, folds_reg_163, alpha=1.0
    ))
    summary["regression"].append(run_frozen_regressor(
        "audio_egemaps_xgboost", "xgboost", X_tr_eg, y_tr_s, p_tr_a, X_dv_eg, p_dv_a, y_dv_s, None, None, None, folds_reg_163
    ))

    # 4. Text Regression
    p_tr_wms, X_tr_wms = load_text_split("whole__mean_std", "train", "ref")
    p_dv_wms_r, X_dv_wms_r = load_text_split("whole__mean_std", "dev", "ref")
    p_dv_wms_a, X_dv_wms_a = load_text_split("whole__mean_std", "dev", "asr")
    summary["regression"].append(run_frozen_regressor(
        "text_whole_mean_std_ridge", "ridge", X_tr_wms, y_tr_s, p_tr_wms, X_dv_wms_r, p_dv_wms_r, y_dv_s, X_dv_wms_a, p_dv_wms_a, y_dv_s, folds_reg_163, alpha=0.001
    ))

    p_tr_mm, X_tr_mm = load_text_split("middle__mean", "train", "ref")
    p_dv_mm_r, X_dv_mm_r = load_text_split("middle__mean", "dev", "ref")
    p_dv_mm_a, X_dv_mm_a = load_text_split("middle__mean", "dev", "asr")
    summary["regression"].append(run_frozen_regressor(
        "text_middle_mean_ridge", "ridge", X_tr_mm, y_tr_s, p_tr_mm, X_dv_mm_r, p_dv_mm_r, y_dv_s, X_dv_mm_a, p_dv_mm_a, y_dv_s, folds_reg_163, alpha=500.0
    ))

    (FROZEN_OUT_DIR / "unimodal_freeze_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Stage 2 Unimodal Freeze Complete!", flush=True)
    print("Classification:", json.dumps(summary["classification"], indent=2))
    print("Regression:", json.dumps(summary["regression"], indent=2))


if __name__ == "__main__":
    main()
