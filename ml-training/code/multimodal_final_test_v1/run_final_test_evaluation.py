"""
Phase 24: One-Time, Zero-Leakage Final Evaluation on Official E-DAIC Test Split (N=56).

Refits all locked Phase 23 unimodal and multimodal models on Train + Dev (N=219 full,
N=211 complete-segment concat__mean), calibrates binary thresholds strictly via 5-fold
OOF inside Train + Dev, exports frozen .joblib pipelines + manifest.json with < 1e-7
reload parity, and evaluates ONCE on Official Test Reference and Official Test ASR.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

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

OUT_DIR = OUTPUTS_DIR / "multimodal_final_test_v1"
MODELS_DIR = OUT_DIR / "models"
PRED_DIR = OUT_DIR / "predictions"
REPORTS_DIR = OUT_DIR / "reports"
for d in (OUT_DIR, MODELS_DIR, PRED_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def _make_block_scaler(audio_dim: int = 124) -> ColumnTransformer:
    """Built-in scikit-learn blockwise StandardScaler for [audio, text] (zero custom pickle deps)."""
    return ColumnTransformer(
        transformers=[
            ("audio", StandardScaler(), slice(0, audio_dim)),
            ("text", StandardScaler(), slice(audio_dim, None)),
        ]
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _tune_threshold_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    best_t, best_f1, best_auc = 0.5, -1.0, -1.0
    qs = np.unique(np.quantile(y_score, np.linspace(0.05, 0.95, 181)))
    cands = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), qs]))
    for t in cands:
        pred = (y_score >= t).astype(np.int64)
        m = compute_classification_metrics(y_true, pred, y_score=y_score)
        if m.f1 > best_f1 + 1e-12 or (abs(m.f1 - best_f1) <= 1e-12 and m.roc_auc > best_auc):
            best_f1, best_auc, best_t = m.f1, m.roc_auc, float(t)
    return best_t


def _cls_bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray, n_boot: int = 1000, seed: int = RANDOM_SEED
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    f1s, aucs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_classification_metrics(y_true[idx], y_pred[idx], y_score=y_score[idx])
        f1s.append(m.f1)
        aucs.append(m.roc_auc)
    return {
        "f1_ci_low": float(np.percentile(f1s, 2.5)),
        "f1_ci_high": float(np.percentile(f1s, 97.5)),
        "auc_ci_low": float(np.percentile(aucs, 2.5)),
        "auc_ci_high": float(np.percentile(aucs, 97.5)),
    }


def _reg_bootstrap_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = RANDOM_SEED
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    cccs, rmses = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(y_true[idx]) < 1e-8:
            continue
        m = compute_regression_metrics(y_true[idx], y_pred[idx])
        cccs.append(m.ccc)
        rmses.append(m.rmse)
    return {
        "ccc_ci_low": float(np.percentile(cccs, 2.5)),
        "ccc_ci_high": float(np.percentile(cccs, 97.5)),
        "rmse_ci_low": float(np.percentile(rmses, 2.5)),
        "rmse_ci_high": float(np.percentile(rmses, 97.5)),
    }


def _load_audio_split(split: str) -> Tuple[np.ndarray, np.ndarray]:
    if split in ("train", "dev"):
        df = pd.read_csv(DATASET_DIR / "raw_audio_parity_v1" / "raw_combined__mean_std.csv")
        test_cols_df = pd.read_csv(DATASET_DIR / "multimodal_final_test_v1" / "audio" / "test_audio_combined_124.csv", nrows=1)
        feat_cols = [c for c in test_cols_df.columns if c != "Participant_ID"]
        assert len(feat_cols) == 124
        sub = df[df["split"] == split].sort_values("Participant_ID")
        pids = sub["Participant_ID"].to_numpy(dtype=np.int64)
        return pids, sub[feat_cols].to_numpy(dtype=np.float64)
    if split == "test":
        pids = pd.read_csv(DATASET_DIR / "multimodal_final_test_v1" / "audio" / "test_audio_pids.csv")["Participant_ID"].to_numpy(dtype=np.int64)
        X = np.load(DATASET_DIR / "multimodal_final_test_v1" / "audio" / "test_audio_combined_124.npy").astype(np.float64)
        assert X.shape[1] == 124
        return pids, X
    raise ValueError(split)


def _load_text_split(rep: str, split: str, source: str) -> Tuple[np.ndarray, np.ndarray]:
    if source == "ref":
        base = DATASET_DIR / "text_distilbert_v1" / "features" / split
    elif source == "asr" and split == "test":
        base = DATASET_DIR / "multimodal_final_test_v1" / "asr"
    else:
        raise ValueError((split, source))
    pids = pd.read_csv(base / f"{rep}__pids.csv")["Participant_ID"].to_numpy(dtype=np.int64)
    X = np.load(base / f"{rep}.npy").astype(np.float64)
    order = np.argsort(pids)
    return pids[order], X[order]


def _align_by_pids(
    pids_a: np.ndarray, X_a: np.ndarray, pids_t: np.ndarray, X_t: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    map_a = {int(p): i for i, p in enumerate(pids_a)}
    common = [int(p) for p in pids_t if int(p) in map_a]
    idx_a = [map_a[p] for p in common]
    map_t = {int(p): i for i, p in enumerate(pids_t)}
    idx_t = [map_t[p] for p in common]
    return np.array(common, dtype=np.int64), X_a[idx_a], X_t[idx_t]


def _paired_bootstrap_cls(df_f: pd.DataFrame, df_u: pd.DataFrame, n_boot: int = 1000, seed: int = RANDOM_SEED) -> Dict[str, float]:
    m = df_f.merge(df_u, on="Participant_ID", suffixes=("_f", "_u"))
    y = m["y_true_f"].to_numpy(dtype=int)
    sf, pf = m["y_score_f"].to_numpy(dtype=float), m["y_pred_f"].to_numpy(dtype=int)
    su, pu = m["y_score_u"].to_numpy(dtype=float), m["y_pred_u"].to_numpy(dtype=int)
    mf = compute_classification_metrics(y, pf, y_score=sf)
    mu = compute_classification_metrics(y, pu, y_score=su)
    rng = np.random.default_rng(seed)
    n = len(y)
    df1, dauc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        bf = compute_classification_metrics(y[idx], pf[idx], y_score=sf[idx])
        bu = compute_classification_metrics(y[idx], pu[idx], y_score=su[idx])
        df1.append(bf.f1 - bu.f1)
        dauc.append(bf.roc_auc - bu.roc_auc)
    return {
        "n_paired": n,
        "fusion_f1": mf.f1, "unimodal_f1": mu.f1, "delta_f1": mf.f1 - mu.f1,
        "delta_f1_ci_low": float(np.percentile(df1, 2.5)), "delta_f1_ci_high": float(np.percentile(df1, 97.5)),
        "fusion_auc": mf.roc_auc, "unimodal_auc": mu.roc_auc, "delta_auc": mf.roc_auc - mu.roc_auc,
        "delta_auc_ci_low": float(np.percentile(dauc, 2.5)), "delta_auc_ci_high": float(np.percentile(dauc, 97.5)),
    }


def _paired_bootstrap_reg(df_f: pd.DataFrame, df_u: pd.DataFrame, n_boot: int = 1000, seed: int = RANDOM_SEED) -> Dict[str, float]:
    m = df_f.merge(df_u, on="Participant_ID", suffixes=("_f", "_u"))
    y = m["y_true_f"].to_numpy(dtype=float)
    pf, pu = m["y_pred_f"].to_numpy(dtype=float), m["y_pred_u"].to_numpy(dtype=float)
    mf = compute_regression_metrics(y, pf)
    mu = compute_regression_metrics(y, pu)
    rng = np.random.default_rng(seed)
    n = len(y)
    dccc, drmse = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(y[idx]) < 1e-8:
            continue
        bf = compute_regression_metrics(y[idx], pf[idx])
        bu = compute_regression_metrics(y[idx], pu[idx])
        dccc.append(bf.ccc - bu.ccc)
        drmse.append(bf.rmse - bu.rmse)
    return {
        "n_paired": n,
        "fusion_ccc": mf.ccc, "unimodal_ccc": mu.ccc, "delta_ccc": mf.ccc - mu.ccc,
        "delta_ccc_ci_low": float(np.percentile(dccc, 2.5)), "delta_ccc_ci_high": float(np.percentile(dccc, 97.5)),
        "fusion_rmse": mf.rmse, "unimodal_rmse": mu.rmse, "delta_rmse": mf.rmse - mu.rmse,
        "delta_rmse_ci_low": float(np.percentile(drmse, 2.5)), "delta_rmse_ci_high": float(np.percentile(drmse, 97.5)),
    }


def _fit_svc_platt(X: np.ndarray, y: np.ndarray, C: float, class_weight: str | None) -> Dict[str, Any]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_margin = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(C=C, class_weight=class_weight, max_iter=10000, random_state=RANDOM_SEED)),
        ])
        pipe.fit(X[tr], y[tr])
        oof_margin[va] = pipe.decision_function(X[va])
    platt = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED)
    platt.fit(oof_margin.reshape(-1, 1), y)
    oof_prob = platt.predict_proba(oof_margin.reshape(-1, 1))[:, 1]
    tau = _tune_threshold_f1(y, oof_prob)
    full_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(C=C, class_weight=class_weight, max_iter=10000, random_state=RANDOM_SEED)),
    ])
    full_pipe.fit(X, y)
    return {"pipeline": full_pipe, "platt": platt, "tau": tau, "oof_margin": oof_margin, "oof_prob": oof_prob}


def _predict_svc_platt(bundle: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    margin = bundle["pipeline"].decision_function(X)
    prob = bundle["platt"].predict_proba(margin.reshape(-1, 1))[:, 1]
    pred = (prob >= bundle["tau"]).astype(np.int64)
    return margin, prob, pred


def main() -> None:
    splits = load_official_splits()
    labels = splits.labels_df
    train_set = set(splits.train_pids)
    dev_set = set(splits.dev_pids)
    test_set = set(splits.test_pids)
    assert len(train_set) == 163 and len(dev_set) == 56 and len(test_set) == 56
    assert (train_set | dev_set).isdisjoint(test_set)

    # Load Audio Train, Dev, Test
    p_tr_a, X_tr_a = _load_audio_split("train")
    p_dv_a, X_dv_a = _load_audio_split("dev")
    p_te_a, X_te_a = _load_audio_split("test")
    p_td_a = np.concatenate([p_tr_a, p_dv_a])
    order_td = np.argsort(p_td_a)
    p_td_a = p_td_a[order_td]
    X_td_a = np.vstack([X_tr_a, X_dv_a])[order_td]
    assert set(p_td_a) == (train_set | dev_set) and set(p_td_a).isdisjoint(test_set)
    assert set(p_te_a) == test_set

    y_td_b = labels.loc[p_td_a, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
    y_td_s = labels.loc[p_td_a, TARGET_REGRESSION].to_numpy(dtype=np.float64)
    y_te_b = labels.loc[p_te_a, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
    y_te_s = labels.loc[p_te_a, TARGET_REGRESSION].to_numpy(dtype=np.float64)

    # Load Text Train+Dev and Test (Ref & ASR)
    def _load_td_text(rep: str) -> Tuple[np.ndarray, np.ndarray]:
        p1, x1 = _load_text_split(rep, "train", "ref")
        p2, x2 = _load_text_split(rep, "dev", "ref")
        p = np.concatenate([p1, p2])
        o = np.argsort(p)
        return p[o], np.vstack([x1, x2])[o]

    p_td_wm, X_td_wm = _load_td_text("whole__median")
    p_td_cm, X_td_cm = _load_td_text("concat__mean")
    p_td_wms, X_td_wms = _load_td_text("whole__mean_std")
    assert np.array_equal(p_td_wm, p_td_a) and np.array_equal(p_td_wms, p_td_a)
    assert len(p_td_cm) == 211 and set(p_td_cm).isdisjoint(test_set)

    p_te_wm_r, X_te_wm_r = _load_text_split("whole__median", "test", "ref")
    p_te_wm_a, X_te_wm_a = _load_text_split("whole__median", "test", "asr")
    p_te_wms_r, X_te_wms_r = _load_text_split("whole__mean_std", "test", "ref")
    p_te_wms_a, X_te_wms_a = _load_text_split("whole__mean_std", "test", "asr")
    p_te_cm_r, X_te_cm_r = _load_text_split("concat__mean", "test", "ref")
    p_te_cm_a, X_te_cm_a = _load_text_split("concat__mean", "test", "asr")
    assert np.array_equal(p_te_wm_r, p_te_a) and np.array_equal(p_te_wm_a, p_te_a)
    assert np.array_equal(p_te_wms_r, p_te_a) and np.array_equal(p_te_wms_a, p_te_a)

    # Aligned concat__mean bundles
    p_td_c, X_td_a_c, X_td_t_c = _align_by_pids(p_td_a, X_td_a, p_td_cm, X_td_cm)
    y_td_b_c = labels.loc[p_td_c, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
    p_te_c_r, X_te_a_c_r, X_te_t_c_r = _align_by_pids(p_te_a, X_te_a, p_te_cm_r, X_te_cm_r)
    y_te_b_c_r = labels.loc[p_te_c_r, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
    p_te_c_a, X_te_a_c_a, X_te_t_c_a = _align_by_pids(p_te_a, X_te_a, p_te_cm_a, X_te_cm_a)
    y_te_b_c_a = labels.loc[p_te_c_a, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)

    cls_rows: List[Dict[str, Any]] = []
    reg_rows: List[Dict[str, Any]] = []
    manifest_models: Dict[str, Any] = {}

    def _record_cls(model_id: str, family: str, text_rep: str, condition: str, pids: np.ndarray, y_t: np.ndarray, y_s: np.ndarray, y_p: np.ndarray, params: str) -> None:
        assert np.all((y_s >= 0.0) & (y_s <= 1.0)) and np.all(np.isfinite(y_s))
        m = compute_classification_metrics(y_t, y_p, y_score=y_s)
        ci = _cls_bootstrap_ci(y_t, y_p, y_s)
        pd.DataFrame({"Participant_ID": pids, "y_true": y_t, "y_score": y_s, "y_pred": y_p}).to_csv(
            PRED_DIR / f"cls__{model_id}__{condition}.csv", index=False
        )
        cls_rows.append({
            "model_id": model_id, "family": family, "text_rep": text_rep, "condition": condition,
            "n_samples": len(y_t), "selected_params": params,
            "f1": m.f1, "roc_auc": m.roc_auc, "pr_auc": m.average_precision,
            "balanced_accuracy": m.balanced_accuracy, "accuracy": m.accuracy,
            "precision": m.precision, "recall": m.recall,
            "tp": m.tp, "fp": m.fp, "fn": m.fn, "tn": m.tn, **ci,
        })

    def _record_reg(model_id: str, family: str, text_rep: str, condition: str, pids: np.ndarray, y_t: np.ndarray, y_p: np.ndarray, params: str) -> None:
        assert np.all(np.isfinite(y_p))
        m = compute_regression_metrics(y_t, y_p)
        y_clamp = np.clip(y_p, 0.0, 24.0)
        mc = compute_regression_metrics(y_t, y_clamp)
        ci = _reg_bootstrap_ci(y_t, y_p)
        pearson_r = float(np.corrcoef(y_t, y_p)[0, 1])
        spread_ratio = float(np.std(y_p, ddof=1) / np.std(y_t, ddof=1))
        pd.DataFrame({"Participant_ID": pids, "y_true": y_t, "y_pred": y_p, "residual": y_t - y_p}).to_csv(
            PRED_DIR / f"reg__{model_id}__{condition}.csv", index=False
        )
        reg_rows.append({
            "model_id": model_id, "family": family, "text_rep": text_rep, "condition": condition,
            "n_samples": len(y_t), "selected_params": params,
            "ccc": m.ccc, "rmse": m.rmse, "mae": m.mae, "r2": m.r2,
            "pearson_r": pearson_r, "spread_ratio": spread_ratio,
            "rmse_clamped_0_24": mc.rmse, "mae_clamped_0_24": mc.mae, **ci,
        })

    # =========================================================================
    # 1. CLASSIFICATION MODELS (Train+Dev N=219 / N=211 -> Official Test)
    # =========================================================================
    audio_cls = _fit_svc_platt(X_td_a, y_td_b, C=1.0, class_weight=None)
    _, p_te_au, pred_te_au = _predict_svc_platt(audio_cls, X_te_a)
    _record_cls("unimodal_audio_combined_124", "unimodal_audio", "none", "test_audio", p_te_a, y_te_b, p_te_au, pred_te_au, f"C=1.0;tau={audio_cls['tau']:.4f}")

    text_wm_cls = _fit_svc_platt(X_td_wm, y_td_b, C=0.001, class_weight=None)
    _, p_te_wmr, pred_te_wmr = _predict_svc_platt(text_wm_cls, X_te_wm_r)
    _, p_te_wma, pred_te_wma = _predict_svc_platt(text_wm_cls, X_te_wm_a)
    _record_cls("unimodal_text_whole_median", "unimodal_text", "whole__median", "test_ref", p_te_wm_r, y_te_b, p_te_wmr, pred_te_wmr, f"C=0.001;tau={text_wm_cls['tau']:.4f}")
    _record_cls("unimodal_text_whole_median", "unimodal_text", "whole__median", "test_asr", p_te_wm_a, y_te_b, p_te_wma, pred_te_wma, f"C=0.001;tau={text_wm_cls['tau']:.4f}")

    text_cm_cls = _fit_svc_platt(X_td_t_c, y_td_b_c, C=0.001, class_weight="balanced")
    _, p_te_cmr, pred_te_cmr = _predict_svc_platt(text_cm_cls, X_te_t_c_r)
    _, p_te_cma, pred_te_cma = _predict_svc_platt(text_cm_cls, X_te_t_c_a)
    _record_cls("unimodal_text_concat_mean", "unimodal_text", "concat__mean", "test_ref", p_te_c_r, y_te_b_c_r, p_te_cmr, pred_te_cmr, f"C=0.001;cw=balanced;tau={text_cm_cls['tau']:.4f}")
    _record_cls("unimodal_text_concat_mean", "unimodal_text", "concat__mean", "test_asr", p_te_c_a, y_te_b_c_a, p_te_cma, pred_te_cma, f"C=0.001;cw=balanced;tau={text_cm_cls['tau']:.4f}")

    # Primary Full-Cohort Classification: early_logreg__whole_median
    skf_219 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    X_td_early_wm = np.hstack([X_td_a, X_td_wm])
    oof_ewm = np.zeros(len(y_td_b), dtype=np.float64)
    for tr, va in skf_219.split(X_td_early_wm, y_td_b):
        pl = Pipeline([("scaler", _make_block_scaler(124)), ("clf", LogisticRegression(C=0.005, class_weight=None, max_iter=5000, random_state=RANDOM_SEED))])
        pl.fit(X_td_early_wm[tr], y_td_b[tr])
        oof_ewm[va] = pl.predict_proba(X_td_early_wm[va])[:, 1]
    tau_ewm = _tune_threshold_f1(y_td_b, oof_ewm)
    pipe_ewm = Pipeline([("scaler", _make_block_scaler(124)), ("clf", LogisticRegression(C=0.005, class_weight=None, max_iter=5000, random_state=RANDOM_SEED))])
    pipe_ewm.fit(X_td_early_wm, y_td_b)
    p_ewm_path = MODELS_DIR / "early_logreg__whole_median.joblib"
    joblib.dump({"pipeline": pipe_ewm, "tau": tau_ewm, "audio_dim": 124, "text_dim": 768}, p_ewm_path)
    rel_ewm = joblib.load(p_ewm_path)
    X_te_early_wm_r = np.hstack([X_te_a, X_te_wm_r])
    X_te_early_wm_a = np.hstack([X_te_a, X_te_wm_a])
    s_ewm_r = pipe_ewm.predict_proba(X_te_early_wm_r)[:, 1]
    s_ewm_a = pipe_ewm.predict_proba(X_te_early_wm_a)[:, 1]
    max_diff_ewm = float(max(np.max(np.abs(s_ewm_r - rel_ewm["pipeline"].predict_proba(X_te_early_wm_r)[:, 1])), np.max(np.abs(s_ewm_a - rel_ewm["pipeline"].predict_proba(X_te_early_wm_a)[:, 1]))))
    assert max_diff_ewm < 1e-7
    _record_cls("early_logreg__whole_median", "early_fusion", "whole__median", "test_ref", p_te_a, y_te_b, s_ewm_r, (s_ewm_r >= tau_ewm).astype(int), f"C=0.005;cw=None;tau={tau_ewm:.4f}")
    _record_cls("early_logreg__whole_median", "early_fusion", "whole__median", "test_asr", p_te_a, y_te_b, s_ewm_a, (s_ewm_a >= tau_ewm).astype(int), f"C=0.005;cw=None;tau={tau_ewm:.4f}")
    manifest_models["early_logreg__whole_median"] = {"file": p_ewm_path.name, "sha256": _sha256(p_ewm_path), "reload_max_diff": max_diff_ewm, "tau": tau_ewm, "n_train_dev": int(len(y_td_b)), "feature_dim": 892}

    # Primary Long-Session Classification: early_logreg__concat_mean
    skf_211 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    X_td_early_cm = np.hstack([X_td_a_c, X_td_t_c])
    oof_ecm = np.zeros(len(y_td_b_c), dtype=np.float64)
    for tr, va in skf_211.split(X_td_early_cm, y_td_b_c):
        pl = Pipeline([("scaler", _make_block_scaler(124)), ("clf", LogisticRegression(C=0.0005, class_weight="balanced", max_iter=5000, random_state=RANDOM_SEED))])
        pl.fit(X_td_early_cm[tr], y_td_b_c[tr])
        oof_ecm[va] = pl.predict_proba(X_td_early_cm[va])[:, 1]
    tau_ecm = _tune_threshold_f1(y_td_b_c, oof_ecm)
    pipe_ecm = Pipeline([("scaler", _make_block_scaler(124)), ("clf", LogisticRegression(C=0.0005, class_weight="balanced", max_iter=5000, random_state=RANDOM_SEED))])
    pipe_ecm.fit(X_td_early_cm, y_td_b_c)
    p_ecm_path = MODELS_DIR / "early_logreg__concat_mean.joblib"
    joblib.dump({"pipeline": pipe_ecm, "tau": tau_ecm, "audio_dim": 124, "text_dim": 2304}, p_ecm_path)
    rel_ecm = joblib.load(p_ecm_path)
    X_te_early_cm_r = np.hstack([X_te_a_c_r, X_te_t_c_r])
    X_te_early_cm_a = np.hstack([X_te_a_c_a, X_te_t_c_a])
    s_ecm_r = pipe_ecm.predict_proba(X_te_early_cm_r)[:, 1]
    s_ecm_a = pipe_ecm.predict_proba(X_te_early_cm_a)[:, 1]
    max_diff_ecm = float(max(np.max(np.abs(s_ecm_r - rel_ecm["pipeline"].predict_proba(X_te_early_cm_r)[:, 1])), np.max(np.abs(s_ecm_a - rel_ecm["pipeline"].predict_proba(X_te_early_cm_a)[:, 1]))))
    assert max_diff_ecm < 1e-7
    _record_cls("early_logreg__concat_mean", "early_fusion", "concat__mean", "test_ref", p_te_c_r, y_te_b_c_r, s_ecm_r, (s_ecm_r >= tau_ecm).astype(int), f"C=0.0005;cw=balanced;tau={tau_ecm:.4f}")
    _record_cls("early_logreg__concat_mean", "early_fusion", "concat__mean", "test_asr", p_te_c_a, y_te_b_c_a, s_ecm_a, (s_ecm_a >= tau_ecm).astype(int), f"C=0.0005;cw=balanced;tau={tau_ecm:.4f}")
    manifest_models["early_logreg__concat_mean"] = {"file": p_ecm_path.name, "sha256": _sha256(p_ecm_path), "reload_max_diff": max_diff_ecm, "tau": tau_ecm, "n_train_dev": int(len(y_td_b_c)), "feature_dim": 2428}

    # Late-Fusion References: late_convex_blend__concat_mean & late_logreg_meta__whole_median
    map_au_td = {int(p): float(prob) for p, prob in zip(p_td_a, audio_cls["oof_prob"])}
    oof_au_c = np.array([map_au_td[int(p)] for p in p_td_c])
    oof_lcb = 0.20 * oof_au_c + 0.80 * text_cm_cls["oof_prob"]
    tau_lcb = _tune_threshold_f1(y_td_b_c, oof_lcb)
    map_au_te = {int(p): float(prob) for p, prob in zip(p_te_a, p_te_au)}
    s_lcb_r = 0.20 * np.array([map_au_te[int(p)] for p in p_te_c_r]) + 0.80 * p_te_cmr
    s_lcb_a = 0.20 * np.array([map_au_te[int(p)] for p in p_te_c_a]) + 0.80 * p_te_cma
    _record_cls("late_convex_blend__concat_mean", "late_fusion", "concat__mean", "test_ref", p_te_c_r, y_te_b_c_r, s_lcb_r, (s_lcb_r >= tau_lcb).astype(int), f"w_a=0.20;w_t=0.80;tau={tau_lcb:.4f}")
    _record_cls("late_convex_blend__concat_mean", "late_fusion", "concat__mean", "test_asr", p_te_c_a, y_te_b_c_a, s_lcb_a, (s_lcb_a >= tau_lcb).astype(int), f"w_a=0.20;w_t=0.80;tau={tau_lcb:.4f}")

    X_meta_td = np.column_stack([audio_cls["oof_margin"], text_wm_cls["oof_margin"]])
    oof_meta = np.zeros(len(y_td_b), dtype=np.float64)
    for tr, va in skf_219.split(X_meta_td, y_td_b):
        mp = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.01, class_weight=None, max_iter=5000, random_state=RANDOM_SEED))])
        mp.fit(X_meta_td[tr], y_td_b[tr])
        oof_meta[va] = mp.predict_proba(X_meta_td[va])[:, 1]
    tau_meta = _tune_threshold_f1(y_td_b, oof_meta)
    meta_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(C=0.01, class_weight=None, max_iter=5000, random_state=RANDOM_SEED))])
    meta_pipe.fit(X_meta_td, y_td_b)
    m_au_te = audio_cls["pipeline"].decision_function(X_te_a)
    m_wm_r_te = text_wm_cls["pipeline"].decision_function(X_te_wm_r)
    m_wm_a_te = text_wm_cls["pipeline"].decision_function(X_te_wm_a)
    s_meta_r = meta_pipe.predict_proba(np.column_stack([m_au_te, m_wm_r_te]))[:, 1]
    s_meta_a = meta_pipe.predict_proba(np.column_stack([m_au_te, m_wm_a_te]))[:, 1]
    _record_cls("late_logreg_meta__whole_median", "late_fusion", "whole__median", "test_ref", p_te_a, y_te_b, s_meta_r, (s_meta_r >= tau_meta).astype(int), f"C=0.01;cw=None;tau={tau_meta:.4f}")
    _record_cls("late_logreg_meta__whole_median", "late_fusion", "whole__median", "test_asr", p_te_a, y_te_b, s_meta_a, (s_meta_a >= tau_meta).astype(int), f"C=0.01;cw=None;tau={tau_meta:.4f}")

    # =========================================================================
    # 2. REGRESSION MODELS (Train+Dev N=219 -> Official Test N=56, Unclipped)
    # =========================================================================
    pipe_au_reg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))])
    pipe_au_reg.fit(X_td_a, y_td_s)
    y_te_au_s = pipe_au_reg.predict(X_te_a)
    _record_reg("unimodal_audio_combined_ridge", "unimodal_audio", "none", "test_audio", p_te_a, y_te_s, y_te_au_s, "alpha=1.0")

    pipe_tx_reg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=0.001))])
    pipe_tx_reg.fit(X_td_wms, y_td_s)
    y_te_tx_r = pipe_tx_reg.predict(X_te_wms_r)
    y_te_tx_a = pipe_tx_reg.predict(X_te_wms_a)
    _record_reg("unimodal_text_whole_mean_std_ridge", "unimodal_text", "whole__mean_std", "test_ref", p_te_wms_r, y_te_s, y_te_tx_r, "alpha=0.001")
    _record_reg("unimodal_text_whole_mean_std_ridge", "unimodal_text", "whole__mean_std", "test_asr", p_te_wms_a, y_te_s, y_te_tx_a, "alpha=0.001")

    # Primary Regression: early_ridge__audio_combined_124__whole_mean_std
    X_td_reg_early = np.hstack([X_td_a, X_td_wms])
    pipe_reg_early = Pipeline([("scaler", _make_block_scaler(124)), ("reg", Ridge(alpha=0.001))])
    pipe_reg_early.fit(X_td_reg_early, y_td_s)
    p_reg_early_path = MODELS_DIR / "early_ridge__audio_combined_124__whole_mean_std.joblib"
    joblib.dump({"pipeline": pipe_reg_early, "audio_dim": 124, "text_dim": 1536}, p_reg_early_path)
    rel_reg_early = joblib.load(p_reg_early_path)
    X_te_reg_early_r = np.hstack([X_te_a, X_te_wms_r])
    X_te_reg_early_a = np.hstack([X_te_a, X_te_wms_a])
    y_te_reg_r = pipe_reg_early.predict(X_te_reg_early_r)
    y_te_reg_a = pipe_reg_early.predict(X_te_reg_early_a)
    max_diff_reg_early = float(max(np.max(np.abs(y_te_reg_r - rel_reg_early["pipeline"].predict(X_te_reg_early_r))), np.max(np.abs(y_te_reg_a - rel_reg_early["pipeline"].predict(X_te_reg_early_a)))))
    assert max_diff_reg_early < 1e-7
    _record_reg("early_ridge__audio_combined_124__whole_mean_std", "early_fusion", "whole__mean_std", "test_ref", p_te_a, y_te_s, y_te_reg_r, "alpha=0.001")
    _record_reg("early_ridge__audio_combined_124__whole_mean_std", "early_fusion", "whole__mean_std", "test_asr", p_te_a, y_te_s, y_te_reg_a, "alpha=0.001")
    manifest_models["early_ridge__audio_combined_124__whole_mean_std"] = {"file": p_reg_early_path.name, "sha256": _sha256(p_reg_early_path), "reload_max_diff": max_diff_reg_early, "n_train_dev": int(len(y_td_s)), "feature_dim": 1660}

    # Fallback Regression: late_convex__audio_combined_ridge__text_whole_mean_std_ridge
    p_reg_late_path = MODELS_DIR / "late_convex__audio_combined_ridge__text_whole_mean_std_ridge.joblib"
    joblib.dump({"audio_pipeline": pipe_au_reg, "text_pipeline": pipe_tx_reg, "w_audio": 0.10, "w_text": 0.90}, p_reg_late_path)
    rel_reg_late = joblib.load(p_reg_late_path)
    y_te_late_r = 0.10 * y_te_au_s + 0.90 * y_te_tx_r
    y_te_late_a = 0.10 * y_te_au_s + 0.90 * y_te_tx_a
    y_rel_late_r = rel_reg_late["w_audio"] * rel_reg_late["audio_pipeline"].predict(X_te_a) + rel_reg_late["w_text"] * rel_reg_late["text_pipeline"].predict(X_te_wms_r)
    max_diff_reg_late = float(np.max(np.abs(y_te_late_r - y_rel_late_r)))
    assert max_diff_reg_late < 1e-7
    _record_reg("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "late_fusion", "whole__mean_std", "test_ref", p_te_a, y_te_s, y_te_late_r, "w_a=0.10;w_t=0.90")
    _record_reg("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "late_fusion", "whole__mean_std", "test_asr", p_te_a, y_te_s, y_te_late_a, "w_a=0.10;w_t=0.90")
    manifest_models["late_convex__audio_combined_ridge__text_whole_mean_std_ridge"] = {"file": p_reg_late_path.name, "sha256": _sha256(p_reg_late_path), "reload_max_diff": max_diff_reg_late, "n_train_dev": int(len(y_td_s)), "w_audio": 0.10, "w_text": 0.90}

    # Save tables
    df_cls = pd.DataFrame(cls_rows)
    df_reg = pd.DataFrame(reg_rows)
    df_cls.to_csv(REPORTS_DIR / "classification_test_metrics.csv", index=False)
    df_reg.to_csv(REPORTS_DIR / "regression_test_metrics.csv", index=False)

    # Paired bootstrap deltas (Fusion - Best Unimodal)
    boot_rows: List[Dict[str, Any]] = []
    for fuse_id, uni_id, cond in [
        ("early_logreg__whole_median", "unimodal_text_whole_median", "test_ref"),
        ("early_logreg__whole_median", "unimodal_text_whole_median", "test_asr"),
        ("early_logreg__concat_mean", "unimodal_text_concat_mean", "test_ref"),
        ("early_logreg__concat_mean", "unimodal_text_concat_mean", "test_asr"),
        ("late_convex_blend__concat_mean", "unimodal_text_concat_mean", "test_ref"),
        ("late_convex_blend__concat_mean", "unimodal_text_concat_mean", "test_asr"),
        ("late_logreg_meta__whole_median", "unimodal_text_whole_median", "test_ref"),
        ("late_logreg_meta__whole_median", "unimodal_text_whole_median", "test_asr"),
        ("early_logreg__whole_median", "unimodal_audio_combined_124", "test_ref"),
    ]:
        df_f = pd.read_csv(PRED_DIR / f"cls__{fuse_id}__{cond}.csv")
        u_cond = "test_audio" if uni_id.startswith("unimodal_audio") else cond
        df_u = pd.read_csv(PRED_DIR / f"cls__{uni_id}__{u_cond}.csv")
        boot_rows.append({"task": "classification", "fusion_model": fuse_id, "unimodal_baseline": uni_id, "condition": cond, **_paired_bootstrap_cls(df_f, df_u)})

    for fuse_id, uni_id, cond in [
        ("early_ridge__audio_combined_124__whole_mean_std", "unimodal_text_whole_mean_std_ridge", "test_ref"),
        ("early_ridge__audio_combined_124__whole_mean_std", "unimodal_text_whole_mean_std_ridge", "test_asr"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "unimodal_text_whole_mean_std_ridge", "test_ref"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "unimodal_text_whole_mean_std_ridge", "test_asr"),
        ("early_ridge__audio_combined_124__whole_mean_std", "unimodal_audio_combined_ridge", "test_ref"),
    ]:
        df_f = pd.read_csv(PRED_DIR / f"reg__{fuse_id}__{cond}.csv")
        u_cond = "test_audio" if uni_id.startswith("unimodal_audio") else cond
        df_u = pd.read_csv(PRED_DIR / f"reg__{uni_id}__{u_cond}.csv")
        boot_rows.append({"task": "regression", "fusion_model": fuse_id, "unimodal_baseline": uni_id, "condition": cond, **_paired_bootstrap_reg(df_f, df_u)})

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(REPORTS_DIR / "paired_bootstrap_test_deltas.csv", index=False)

    manifest = {
        "phase": "24_one_time_final_test_evaluation",
        "random_seed": RANDOM_SEED,
        "test_pids_in_training": 0,
        "train_dev_full_n": int(len(p_td_a)),
        "train_dev_concat_n": int(len(p_td_c)),
        "official_test_n": int(len(p_te_a)),
        "official_test_concat_ref_n": int(len(p_te_c_r)),
        "official_test_concat_asr_n": int(len(p_te_c_a)),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "models": manifest_models,
    }
    (MODELS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (REPORTS_DIR / "final_test_summary.json").write_text(
        json.dumps({"classification": cls_rows, "regression": reg_rows, "paired_bootstrap": boot_rows}, indent=2),
        encoding="utf-8",
    )
    print("Phase 24 One-Time Test Evaluation Complete!")
    print("\n--- Classification (Official Test) ---")
    print(df_cls[["model_id", "condition", "n_samples", "f1", "roc_auc", "pr_auc", "balanced_accuracy", "tp", "fp", "fn", "tn"]].to_string(index=False))
    print("\n--- Regression (Official Test) ---")
    print(df_reg[["model_id", "condition", "n_samples", "ccc", "rmse", "mae", "r2", "pearson_r", "spread_ratio", "rmse_clamped_0_24"]].to_string(index=False))


if __name__ == "__main__":
    main()
