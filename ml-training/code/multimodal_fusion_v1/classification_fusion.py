"""
BimodalPsycheAI Phase 23 - Stage 3A: Classification Fusion Pipeline.

Evaluates multimodal classification fusion (Audio Combined 124 + DistilBERT Text)
on BOTH `whole__median` (N=163 Train / N=56 Dev) and `concat__mean` (N=157 Train /
N=54 Dev Ref / N=54 Dev ASR / N=53 Matched Dev Ref∩ASR).

Architectures evaluated:
1. Early Fusion:
   - `early_linearsvc`: Separate block StandardScaler (+ optional L2 block norm),
     LinearSVC tuned via canonical 5-fold CV, Platt-calibrated on Train OOF.
   - `early_logreg`: Separate block StandardScaler (+ optional L2 block norm),
     L2 LogisticRegression tuned via canonical 5-fold CV.
2. Late Fusion (from frozen unimodal predictions):
   - `late_convex_blend`: Convex probability blend `w * p_audio + (1 - w) * p_text`
     with `w` and threshold `tau` tuned strictly on Train OOF.
   - `late_logreg_meta`: 2-feature L2 LogisticRegression meta-learner fit with
     canonical 5-fold CV on Train OOF unimodal predictions (probabilities or margins).
3. Optional Compact Neural Fusion (`neural_bottleneck_mlp`):
   - 1-hidden-layer bottleneck MLP (16+16 -> 32 -> Dropout(0.5) -> 1) evaluated
     via canonical 5-fold CV on Train. Selected for Dev evaluation only if it
     strictly beats the best classical fusion on Train OOF F1 (tie-break ROC-AUC).

Strict Quarantine & Zero Leakage:
- Official Test split (N=56) is NEVER loaded or referenced.
- All scalers, classifiers, Platt calibrators, and decision thresholds are fit
  strictly on Train / Train OOF, never on Dev.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC

# Add ml-training/code to sys.path for shared utils.metrics
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.metrics import compute_classification_metrics  # noqa: E402

SEED = 42
PROJECT_ROOT = CODE_ROOT.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
FUSION_DATA_DIR = DATASET_DIR / "multimodal_fusion_v1"
TEXT_REF_DIR = DATASET_DIR / "text_distilbert_v1" / "features"
TEXT_ASR_DIR = DATASET_DIR / "asr_eval_v1" / "distilbert_features"
UNIMODAL_DIR = PROJECT_ROOT / "outputs" / "multimodal_fusion_v1" / "unimodal_frozen"
OUT_DIR = PROJECT_ROOT / "outputs" / "multimodal_fusion_v1" / "classification"
PRED_DIR = OUT_DIR / "predictions"

C_GRID = [0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 1.0]
CLASS_WEIGHT_GRID = [None, "balanced"]
NORM_MODE_GRID = ["std", "std_l2"]


def set_global_seed(seed: int = SEED) -> None:
    """Set deterministic seeds for numpy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tune_threshold_f1(
    y_true: np.ndarray,
    y_score: np.ndarray,
    min_thresh: float = 0.05,
    max_thresh: float = 0.95,
    step: float = 0.005,
) -> Tuple[float, float]:
    """
    Find decision threshold maximizing positive-class F1 on Train OOF scores.
    Tie-breaks by closest threshold to 0.5.
    """
    candidates = np.round(np.arange(min_thresh, max_thresh + 1e-9, step), 4)
    # Also include midpoints of unique scores for finer resolution
    uniq = np.unique(y_score)
    if len(uniq) > 1:
        mids = 0.5 * (uniq[:-1] + uniq[1:])
        candidates = np.unique(np.concatenate([candidates, mids]))

    best_f1 = -1.0
    best_tau = 0.5
    for tau in candidates:
        preds = (y_score >= tau).astype(np.int64)
        f1 = float(f1_score(y_true, preds, pos_label=1, zero_division=0))
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_tau = float(tau)
        elif abs(f1 - best_f1) <= 1e-12:
            if abs(float(tau) - 0.5) < abs(best_tau - 0.5):
                best_tau = float(tau)
    return best_tau, best_f1


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    n_resamples: int = 1000,
    seed: int = SEED,
) -> Tuple[float, float, float, float]:
    """
    Compute 1,000-resample stratified bootstrap 95% CIs for F1 and ROC-AUC.
    Resamples positives and negatives separately with replacement.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)

    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return (np.nan, np.nan, np.nan, np.nan)

    f1_boots = np.empty(n_resamples, dtype=np.float64)
    auc_boots = np.empty(n_resamples, dtype=np.float64)

    for b in range(n_resamples):
        p_sample = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_sample = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_sample, n_sample])
        yt = y_true[idx]
        yp = y_pred[idx]
        ys = y_score[idx]
        f1_boots[b] = f1_score(yt, yp, pos_label=1, zero_division=0)
        auc_boots[b] = roc_auc_score(yt, ys)

    return (
        float(np.percentile(f1_boots, 2.5)),
        float(np.percentile(f1_boots, 97.5)),
        float(np.percentile(auc_boots, 2.5)),
        float(np.percentile(auc_boots, 97.5)),
    )


def load_aligned_feature_bundle(text_rep: str) -> Dict[str, Any]:
    """
    Load and PID-align audio_combined_124 and text features for `whole_median`
    or `concat_mean`, along with canonical `cls_fold` and frozen unimodal CSVs.
    """
    train_labels = pd.read_csv(FUSION_DATA_DIR / "train_labels_163.csv")
    train_folds = pd.read_csv(FUSION_DATA_DIR / "canonical_train_folds_163.csv")
    dev_labels = pd.read_csv(FUSION_DATA_DIR / "dev_labels_56.csv")

    train_meta = train_labels.merge(
        train_folds[["Participant_ID", "cls_fold"]], on="Participant_ID", how="inner"
    )
    train_pid_to_idx = {
        int(pid): i for i, pid in enumerate(train_labels["Participant_ID"].values)
    }
    dev_pid_to_idx = {
        int(pid): i for i, pid in enumerate(dev_labels["Participant_ID"].values)
    }

    audio_train_all = np.load(FUSION_DATA_DIR / "audio_combined_train.npy")
    audio_dev_all = np.load(FUSION_DATA_DIR / "audio_combined_dev.npy")

    if text_rep == "whole_median":
        t_name = "whole__median"
    elif text_rep == "concat_mean":
        t_name = "concat__mean"
    else:
        raise ValueError(f"Unsupported text_rep: {text_rep}")

    def _align_split(
        meta_df: pd.DataFrame,
        audio_arr: np.ndarray,
        pid_to_audio_idx: Dict[int, int],
        text_npy_path: Path,
        text_pid_path: Path,
    ) -> Dict[str, Any]:
        t_pids = pd.read_csv(text_pid_path)
        t_arr = np.load(text_npy_path)
        t_pids["text_row"] = np.arange(len(t_pids))
        merged = meta_df.merge(t_pids, on="Participant_ID", how="inner")
        a_rows = [pid_to_audio_idx[int(p)] for p in merged["Participant_ID"].values]
        t_rows = merged["text_row"].values
        out = {
            "pids": merged["Participant_ID"].values.astype(np.int64),
            "y": merged["PHQ_Binary"].values.astype(np.int64),
            "X_a": audio_arr[a_rows].astype(np.float64),
            "X_t": t_arr[t_rows].astype(np.float64),
        }
        if "cls_fold" in merged.columns:
            out["folds"] = merged["cls_fold"].values.astype(np.int64)
        return out

    train_data = _align_split(
        train_meta,
        audio_train_all,
        train_pid_to_idx,
        TEXT_REF_DIR / "train" / f"{t_name}.npy",
        TEXT_REF_DIR / "train" / f"{t_name}__pids.csv",
    )
    dev_ref_data = _align_split(
        dev_labels,
        audio_dev_all,
        dev_pid_to_idx,
        TEXT_REF_DIR / "dev" / f"{t_name}.npy",
        TEXT_REF_DIR / "dev" / f"{t_name}__pids.csv",
    )
    dev_asr_data = _align_split(
        dev_labels,
        audio_dev_all,
        dev_pid_to_idx,
        TEXT_ASR_DIR / "dev" / f"{t_name}.npy",
        TEXT_ASR_DIR / "dev" / f"{t_name}__pids.csv",
    )

    # Load frozen unimodal predictions for late fusion
    au_oof = pd.read_csv(UNIMODAL_DIR / "cls__audio_combined_124__train_oof.csv")
    au_dev = pd.read_csv(UNIMODAL_DIR / "cls__audio_combined_124__dev_ref.csv")
    tx_oof = pd.read_csv(UNIMODAL_DIR / f"cls__text_{text_rep}__train_oof.csv")
    tx_ref = pd.read_csv(UNIMODAL_DIR / f"cls__text_{text_rep}__dev_ref.csv")
    tx_asr = pd.read_csv(UNIMODAL_DIR / f"cls__text_{text_rep}__dev_asr.csv")

    def _merge_unimodal(
        au_df: pd.DataFrame, tx_df: pd.DataFrame, fold_df: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        m = tx_df[["Participant_ID", "y_true", "y_margin", "y_prob"]].merge(
            au_df[["Participant_ID", "y_margin", "y_prob"]],
            on="Participant_ID",
            how="inner",
            suffixes=("_text", "_audio"),
        )
        if fold_df is not None:
            m = m.merge(
                fold_df[["Participant_ID", "cls_fold"]], on="Participant_ID", how="inner"
            )
        return m

    late_train = _merge_unimodal(au_oof, tx_oof, train_folds)
    late_dev_ref = _merge_unimodal(au_dev, tx_ref)
    late_dev_asr = _merge_unimodal(au_dev, tx_asr)

    return {
        "text_rep": text_rep,
        "train": train_data,
        "dev_ref": dev_ref_data,
        "dev_asr": dev_asr_data,
        "late_train": late_train,
        "late_dev_ref": late_dev_ref,
        "late_dev_asr": late_dev_asr,
    }


def preprocess_early_blocks(
    X_a_tr: np.ndarray,
    X_t_tr: np.ndarray,
    X_a_ev: np.ndarray,
    X_t_ev: np.ndarray,
    norm_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit separate StandardScalers on Train audio and text blocks and transform."""
    sc_a = StandardScaler().fit(X_a_tr)
    sc_t = StandardScaler().fit(X_t_tr)
    Xa_tr_s = sc_a.transform(X_a_tr)
    Xt_tr_s = sc_t.transform(X_t_tr)
    Xa_ev_s = sc_a.transform(X_a_ev)
    Xt_ev_s = sc_t.transform(X_t_ev)

    if norm_mode == "std_l2":
        Xa_tr_s = normalize(Xa_tr_s, norm="l2")
        Xt_tr_s = normalize(Xt_tr_s, norm="l2")
        Xa_ev_s = normalize(Xa_ev_s, norm="l2")
        Xt_ev_s = normalize(Xt_ev_s, norm="l2")
    elif norm_mode != "std":
        raise ValueError(f"Unknown norm_mode: {norm_mode}")

    return np.hstack([Xa_tr_s, Xt_tr_s]), np.hstack([Xa_ev_s, Xt_ev_s])


def run_early_fusion(
    bundle: Dict[str, Any], estimator_type: str
) -> Dict[str, Any]:
    """
    Run Early Fusion (`linearsvc` or `logreg`) with 5-fold CV hyperparameter tuning,
    Train-OOF Platt calibration (for SVM), and Train-OOF threshold selection.
    """
    tr = bundle["train"]
    y_tr = tr["y"]
    folds = tr["folds"]
    unique_folds = np.sort(np.unique(folds))

    best_cfg: Optional[Dict[str, Any]] = None
    best_oof_score: Optional[np.ndarray] = None
    best_oof_f1 = -1.0
    best_oof_auc = -1.0

    for norm_mode in NORM_MODE_GRID:
        for C in C_GRID:
            for cw in CLASS_WEIGHT_GRID:
                oof_raw = np.zeros(len(y_tr), dtype=np.float64)
                for f in unique_folds:
                    va_mask = folds == f
                    tr_mask = ~va_mask
                    X_tr_f, X_va_f = preprocess_early_blocks(
                        tr["X_a"][tr_mask],
                        tr["X_t"][tr_mask],
                        tr["X_a"][va_mask],
                        tr["X_t"][va_mask],
                        norm_mode,
                    )
                    if estimator_type == "linearsvc":
                        clf = LinearSVC(
                            C=C,
                            class_weight=cw,
                            max_iter=10000,
                            random_state=SEED,
                            dual="auto",
                        )
                        clf.fit(X_tr_f, y_tr[tr_mask])
                        oof_raw[va_mask] = clf.decision_function(X_va_f)
                    elif estimator_type == "logreg":
                        clf = LogisticRegression(
                            C=C,
                            class_weight=cw,
                            max_iter=5000,
                            random_state=SEED,
                            solver="lbfgs",
                        )
                        clf.fit(X_tr_f, y_tr[tr_mask])
                        oof_raw[va_mask] = clf.predict_proba(X_va_f)[:, 1]
                    else:
                        raise ValueError(f"Unknown estimator_type: {estimator_type}")

                if estimator_type == "linearsvc":
                    platt = LogisticRegression(C=1.0, solver="lbfgs", random_state=SEED)
                    platt.fit(oof_raw.reshape(-1, 1), y_tr)
                    oof_prob = platt.predict_proba(oof_raw.reshape(-1, 1))[:, 1]
                else:
                    oof_prob = oof_raw

                _, cand_f1 = tune_threshold_f1(y_tr, oof_prob)
                cand_auc = float(roc_auc_score(y_tr, oof_prob))

                if (cand_f1 > best_oof_f1 + 1e-12) or (
                    abs(cand_f1 - best_oof_f1) <= 1e-12 and cand_auc > best_oof_auc
                ):
                    best_oof_f1 = cand_f1
                    best_oof_auc = cand_auc
                    best_oof_score = oof_prob.copy()
                    best_cfg = {
                        "norm_mode": norm_mode,
                        "C": C,
                        "class_weight": str(cw),
                        "oof_raw": oof_raw.copy(),
                    }

    assert best_cfg is not None and best_oof_score is not None
    tau_prob, _ = tune_threshold_f1(y_tr, best_oof_score)
    oof_pred = (best_oof_score >= tau_prob).astype(np.int64)

    # Fit Platt on best Train OOF margins if LinearSVC
    platt_final: Optional[LogisticRegression] = None
    if estimator_type == "linearsvc":
        platt_final = LogisticRegression(C=1.0, solver="lbfgs", random_state=SEED)
        platt_final.fit(best_cfg["oof_raw"].reshape(-1, 1), y_tr)

    # Fit frozen full-Train model and evaluate on Dev Ref & Dev ASR
    cw_val = None if best_cfg["class_weight"] == "None" else best_cfg["class_weight"]
    X_tr_full_ref, X_dev_ref = preprocess_early_blocks(
        tr["X_a"], tr["X_t"], bundle["dev_ref"]["X_a"], bundle["dev_ref"]["X_t"], best_cfg["norm_mode"]
    )
    _, X_dev_asr = preprocess_early_blocks(
        tr["X_a"], tr["X_t"], bundle["dev_asr"]["X_a"], bundle["dev_asr"]["X_t"], best_cfg["norm_mode"]
    )

    if estimator_type == "linearsvc":
        final_clf = LinearSVC(
            C=best_cfg["C"], class_weight=cw_val, max_iter=10000, random_state=SEED, dual="auto"
        )
        final_clf.fit(X_tr_full_ref, y_tr)
        assert platt_final is not None
        ref_prob = platt_final.predict_proba(final_clf.decision_function(X_dev_ref).reshape(-1, 1))[:, 1]
        asr_prob = platt_final.predict_proba(final_clf.decision_function(X_dev_asr).reshape(-1, 1))[:, 1]
    else:
        final_clf = LogisticRegression(
            C=best_cfg["C"], class_weight=cw_val, max_iter=5000, random_state=SEED, solver="lbfgs"
        )
        final_clf.fit(X_tr_full_ref, y_tr)
        ref_prob = final_clf.predict_proba(X_dev_ref)[:, 1]
        asr_prob = final_clf.predict_proba(X_dev_asr)[:, 1]

    selected_params = (
        f"norm={best_cfg['norm_mode']};C={best_cfg['C']};"
        f"cw={best_cfg['class_weight']};tau={tau_prob:.4f}"
    )

    return {
        "selected_params": selected_params,
        "train_oof": (tr["pids"], y_tr, best_oof_score, oof_pred),
        "dev_ref": (
            bundle["dev_ref"]["pids"],
            bundle["dev_ref"]["y"],
            ref_prob,
            (ref_prob >= tau_prob).astype(np.int64),
        ),
        "dev_asr": (
            bundle["dev_asr"]["pids"],
            bundle["dev_asr"]["y"],
            asr_prob,
            (asr_prob >= tau_prob).astype(np.int64),
        ),
    }


def run_late_convex_blend(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    Late Fusion: Convex probability blend `w * p_audio + (1 - w) * p_text`
    with `w in {0.0, 0.05, ..., 1.0}` and `tau` tuned strictly on Train OOF.
    """
    lt = bundle["late_train"]
    y_tr = lt["y_true"].values.astype(np.int64)
    p_a_tr = lt["y_prob_audio"].values.astype(np.float64)
    p_t_tr = lt["y_prob_text"].values.astype(np.float64)

    best_w = 0.5
    best_tau = 0.5
    best_f1 = -1.0
    best_auc = -1.0

    for w in np.round(np.arange(0.0, 1.001, 0.05), 2):
        p_fuse = w * p_a_tr + (1.0 - w) * p_t_tr
        tau, cand_f1 = tune_threshold_f1(y_tr, p_fuse)
        cand_auc = float(roc_auc_score(y_tr, p_fuse))
        if (cand_f1 > best_f1 + 1e-12) or (
            abs(cand_f1 - best_f1) <= 1e-12 and cand_auc > best_auc
        ):
            best_f1 = cand_f1
            best_auc = cand_auc
            best_w = float(w)
            best_tau = float(tau)

    oof_prob = best_w * p_a_tr + (1.0 - best_w) * p_t_tr
    oof_pred = (oof_prob >= best_tau).astype(np.int64)

    lr = bundle["late_dev_ref"]
    ref_prob = best_w * lr["y_prob_audio"].values + (1.0 - best_w) * lr["y_prob_text"].values
    la = bundle["late_dev_asr"]
    asr_prob = best_w * la["y_prob_audio"].values + (1.0 - best_w) * la["y_prob_text"].values

    return {
        "selected_params": f"w_audio={best_w:.2f};w_text={1.0 - best_w:.2f};tau={best_tau:.4f}",
        "train_oof": (lt["Participant_ID"].values.astype(np.int64), y_tr, oof_prob, oof_pred),
        "dev_ref": (
            lr["Participant_ID"].values.astype(np.int64),
            lr["y_true"].values.astype(np.int64),
            ref_prob,
            (ref_prob >= best_tau).astype(np.int64),
        ),
        "dev_asr": (
            la["Participant_ID"].values.astype(np.int64),
            la["y_true"].values.astype(np.int64),
            asr_prob,
            (asr_prob >= best_tau).astype(np.int64),
        ),
    }


def run_late_logreg_meta(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    Late Fusion: 2-feature L2 LogisticRegression meta-learner (with StandardScaler)
    evaluated via canonical 5-fold CV on Train OOF unimodal predictions.
    """
    lt = bundle["late_train"]
    y_tr = lt["y_true"].values.astype(np.int64)
    folds = lt["cls_fold"].values.astype(np.int64)
    unique_folds = np.sort(np.unique(folds))

    lr = bundle["late_dev_ref"]
    la = bundle["late_dev_asr"]

    best_cfg: Optional[Dict[str, Any]] = None
    best_oof_prob: Optional[np.ndarray] = None
    best_f1 = -1.0
    best_auc = -1.0

    for feat_type in ["prob", "margin"]:
        cols = (
            ["y_prob_audio", "y_prob_text"]
            if feat_type == "prob"
            else ["y_margin_audio", "y_margin_text"]
        )
        X_tr_all = lt[cols].values.astype(np.float64)

        for C in [0.01, 0.1, 1.0, 10.0]:
            for cw in CLASS_WEIGHT_GRID:
                oof_prob = np.zeros(len(y_tr), dtype=np.float64)
                for f in unique_folds:
                    va_mask = folds == f
                    tr_mask = ~va_mask
                    sc = StandardScaler().fit(X_tr_all[tr_mask])
                    clf = LogisticRegression(
                        C=C, class_weight=cw, max_iter=1000, random_state=SEED, solver="lbfgs"
                    )
                    clf.fit(sc.transform(X_tr_all[tr_mask]), y_tr[tr_mask])
                    oof_prob[va_mask] = clf.predict_proba(sc.transform(X_tr_all[va_mask]))[:, 1]

                _, cand_f1 = tune_threshold_f1(y_tr, oof_prob)
                cand_auc = float(roc_auc_score(y_tr, oof_prob))
                if (cand_f1 > best_f1 + 1e-12) or (
                    abs(cand_f1 - best_f1) <= 1e-12 and cand_auc > best_auc
                ):
                    best_f1 = cand_f1
                    best_auc = cand_auc
                    best_oof_prob = oof_prob.copy()
                    best_cfg = {"feat_type": feat_type, "C": C, "class_weight": str(cw), "cols": cols}

    assert best_cfg is not None and best_oof_prob is not None
    tau_prob, _ = tune_threshold_f1(y_tr, best_oof_prob)
    oof_pred = (best_oof_prob >= tau_prob).astype(np.int64)

    cw_val = None if best_cfg["class_weight"] == "None" else best_cfg["class_weight"]
    X_tr_full = lt[best_cfg["cols"]].values.astype(np.float64)
    sc_full = StandardScaler().fit(X_tr_full)
    clf_full = LogisticRegression(
        C=best_cfg["C"], class_weight=cw_val, max_iter=1000, random_state=SEED, solver="lbfgs"
    )
    clf_full.fit(sc_full.transform(X_tr_full), y_tr)

    ref_prob = clf_full.predict_proba(sc_full.transform(lr[best_cfg["cols"]].values))[:, 1]
    asr_prob = clf_full.predict_proba(sc_full.transform(la[best_cfg["cols"]].values))[:, 1]

    return {
        "selected_params": (
            f"feat={best_cfg['feat_type']};C={best_cfg['C']};"
            f"cw={best_cfg['class_weight']};tau={tau_prob:.4f}"
        ),
        "train_oof": (lt["Participant_ID"].values.astype(np.int64), y_tr, best_oof_prob, oof_pred),
        "dev_ref": (
            lr["Participant_ID"].values.astype(np.int64),
            lr["y_true"].values.astype(np.int64),
            ref_prob,
            (ref_prob >= tau_prob).astype(np.int64),
        ),
        "dev_asr": (
            la["Participant_ID"].values.astype(np.int64),
            la["y_true"].values.astype(np.int64),
            asr_prob,
            (asr_prob >= tau_prob).astype(np.int64),
        ),
    }


class BottleneckFusionMLP(nn.Module):
    """Compact 1-hidden-layer bimodal bottleneck MLP."""

    def __init__(self, d_a: int, d_t: int, hidden_dim: int = 16, dropout: float = 0.5) -> None:
        super().__init__()
        self.proj_a = nn.Sequential(nn.Linear(d_a, hidden_dim), nn.ReLU())
        self.proj_t = nn.Sequential(nn.Linear(d_t, hidden_dim), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim * 2, 1))

    def forward(self, x_a: torch.Tensor, x_t: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.proj_a(x_a), self.proj_t(x_t)], dim=1)
        return self.head(h).squeeze(-1)


def run_neural_bottleneck_oof(bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    Evaluate compact 1-hidden-layer bottleneck MLP on Train 5-fold CV.
    Returns Train OOF metrics and predictions; Dev is only evaluated if it beats
    the best classical fusion on Train OOF.
    """
    set_global_seed(SEED)
    tr = bundle["train"]
    y_tr = tr["y"]
    folds = tr["folds"]
    unique_folds = np.sort(np.unique(folds))
    d_a, d_t = tr["X_a"].shape[1], tr["X_t"].shape[1]

    oof_prob = np.zeros(len(y_tr), dtype=np.float64)
    for f in unique_folds:
        set_global_seed(SEED + int(f))
        va_mask = folds == f
        tr_mask = ~va_mask

        sc_a = StandardScaler().fit(tr["X_a"][tr_mask])
        sc_t = StandardScaler().fit(tr["X_t"][tr_mask])
        Xa_tr = torch.tensor(sc_a.transform(tr["X_a"][tr_mask]), dtype=torch.float32)
        Xt_tr = torch.tensor(sc_t.transform(tr["X_t"][tr_mask]), dtype=torch.float32)
        y_f_tr = torch.tensor(y_tr[tr_mask], dtype=torch.float32)

        Xa_va = torch.tensor(sc_a.transform(tr["X_a"][va_mask]), dtype=torch.float32)
        Xt_va = torch.tensor(sc_t.transform(tr["X_t"][va_mask]), dtype=torch.float32)

        pos_count = float(y_tr[tr_mask].sum())
        neg_count = float(len(y_tr[tr_mask]) - pos_count)
        pos_weight = torch.tensor([neg_count / max(pos_count, 1.0)], dtype=torch.float32)

        model = BottleneckFusionMLP(d_a, d_t, hidden_dim=16, dropout=0.5)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        model.train()
        for _ in range(80):
            opt.zero_grad()
            logits = model(Xa_tr, Xt_tr)
            loss = loss_fn(logits, y_f_tr)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(Xa_va, Xt_va)
            oof_prob[va_mask] = torch.sigmoid(va_logits).numpy()

    tau_prob, _ = tune_threshold_f1(y_tr, oof_prob)
    oof_pred = (oof_prob >= tau_prob).astype(np.int64)
    cm = compute_classification_metrics(y_tr, oof_pred, y_score=oof_prob, pos_label=1)
    return {
        "selected_params": f"hidden=16+16;dropout=0.5;epochs=80;wd=1e-2;tau={tau_prob:.4f}",
        "train_oof": (tr["pids"], y_tr, oof_prob, oof_pred),
        "oof_f1": cm.f1,
        "oof_auc": cm.roc_auc if cm.roc_auc is not None else 0.0,
    }


def record_condition_metrics(
    rows: List[Dict[str, Any]],
    model_id: str,
    fusion_type: str,
    text_rep: str,
    condition: str,
    selected_params: str,
    pids: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    y_pred: np.ndarray,
    save_preds: bool = True,
) -> Dict[str, Any]:
    """Compute metrics + bootstrap CI, save prediction CSV, and append row."""
    cm = compute_classification_metrics(y_true, y_pred, y_score=y_score, pos_label=1)
    if condition.startswith("dev"):
        f1_lo, f1_hi, auc_lo, auc_hi = stratified_bootstrap_ci(y_true, y_pred, y_score)
    else:
        f1_lo, f1_hi, auc_lo, auc_hi = (np.nan, np.nan, np.nan, np.nan)

    row = {
        "model_id": model_id,
        "fusion_type": fusion_type,
        "text_rep": text_rep,
        "condition": condition,
        "n_samples": int(len(y_true)),
        "selected_params": selected_params,
        "f1": cm.f1,
        "roc_auc": cm.roc_auc,
        "pr_auc": cm.average_precision,
        "balanced_accuracy": cm.balanced_accuracy,
        "accuracy": cm.accuracy,
        "precision": cm.precision,
        "recall": cm.recall,
        "tp": cm.tp,
        "fp": cm.fp,
        "fn": cm.fn,
        "tn": cm.tn,
        "f1_ci_low": f1_lo,
        "f1_ci_high": f1_hi,
        "auc_ci_low": auc_lo,
        "auc_ci_high": auc_hi,
    }
    rows.append(row)

    if save_preds:
        pred_df = pd.DataFrame(
            {
                "Participant_ID": pids,
                "y_true": y_true,
                "y_score": y_score,
                "y_pred": y_pred,
            }
        )
        pred_df.to_csv(PRED_DIR / f"pred__{model_id}__{condition}.csv", index=False)

    return row


def main() -> None:
    set_global_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    metric_rows: List[Dict[str, Any]] = []
    neural_notes: Dict[str, Any] = {}

    for text_rep in ["whole_median", "concat_mean"]:
        bundle = load_aligned_feature_bundle(text_rep)

        classical_models = [
            ("early_linearsvc", "early", run_early_fusion(bundle, "linearsvc")),
            ("early_logreg", "early", run_early_fusion(bundle, "logreg")),
            ("late_convex_blend", "late", run_late_convex_blend(bundle)),
            ("late_logreg_meta", "late", run_late_logreg_meta(bundle)),
        ]

        best_classical_f1 = -1.0
        best_classical_auc = -1.0
        best_classical_id = ""

        # Determine matched53 PIDs if concat_mean
        matched_pids = set(bundle["dev_ref"]["pids"]) & set(bundle["dev_asr"]["pids"])

        for arch_name, fusion_type, res in classical_models:
            model_id = f"{arch_name}__{text_rep}"
            params = res["selected_params"]

            for cond in ["train_oof", "dev_ref", "dev_asr"]:
                pids, yt, ys, yp = res[cond]
                row = record_condition_metrics(
                    metric_rows,
                    model_id,
                    fusion_type,
                    text_rep,
                    cond,
                    params,
                    pids,
                    yt,
                    ys,
                    yp,
                )
                if cond == "train_oof":
                    if (row["f1"] > best_classical_f1 + 1e-12) or (
                        abs(row["f1"] - best_classical_f1) <= 1e-12
                        and (row["roc_auc"] or 0.0) > best_classical_auc
                    ):
                        best_classical_f1 = row["f1"]
                        best_classical_auc = row["roc_auc"] or 0.0
                        best_classical_id = model_id

            if text_rep == "concat_mean":
                for base_cond, match_cond in [
                    ("dev_ref", "dev_ref_matched53"),
                    ("dev_asr", "dev_asr_matched53"),
                ]:
                    pids, yt, ys, yp = res[base_cond]
                    mask = np.isin(pids, list(matched_pids))
                    record_condition_metrics(
                        metric_rows,
                        model_id,
                        fusion_type,
                        text_rep,
                        match_cond,
                        params,
                        pids[mask],
                        yt[mask],
                        ys[mask],
                        yp[mask],
                    )

        # Evaluate optional compact neural fusion on Train OOF
        neural_res = run_neural_bottleneck_oof(bundle)
        n_id = f"neural_bottleneck_mlp__{text_rep}"
        n_pids, n_yt, n_ys, n_yp = neural_res["train_oof"]
        beats_classical = (neural_res["oof_f1"] > best_classical_f1 + 1e-12) or (
            abs(neural_res["oof_f1"] - best_classical_f1) <= 1e-12
            and neural_res["oof_auc"] > best_classical_auc
        )
        record_condition_metrics(
            metric_rows,
            n_id,
            "neural",
            text_rep,
            "train_oof",
            neural_res["selected_params"],
            n_pids,
            n_yt,
            n_ys,
            n_yp,
        )
        neural_notes[text_rep] = {
            "model_id": n_id,
            "train_oof_f1": neural_res["oof_f1"],
            "train_oof_roc_auc": neural_res["oof_auc"],
            "best_classical_id": best_classical_id,
            "best_classical_oof_f1": best_classical_f1,
            "best_classical_oof_roc_auc": best_classical_auc,
            "selected_for_dev": bool(beats_classical),
            "reason": (
                "Selected: beat best classical fusion on Train OOF."
                if beats_classical
                else (
                    f"Not selected: Train OOF F1={neural_res['oof_f1']:.4f}, "
                    f"AUC={neural_res['oof_auc']:.4f} did not beat best classical "
                    f"({best_classical_id}: F1={best_classical_f1:.4f}, "
                    f"AUC={best_classical_auc:.4f})."
                )
            ),
        }

    metrics_df = pd.DataFrame(metric_rows)
    metrics_csv_path = OUT_DIR / "classification_fusion_metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)

    # Summarize best models by Dev Ref F1 and Train OOF F1
    dev_ref_df = metrics_df[metrics_df["condition"] == "dev_ref"].sort_values(
        by=["f1", "roc_auc"], ascending=False
    )
    train_oof_df = metrics_df[metrics_df["condition"] == "train_oof"].sort_values(
        by=["f1", "roc_auc"], ascending=False
    )

    summary = {
        "seed": SEED,
        "best_by_train_oof": train_oof_df.iloc[0].to_dict(),
        "best_by_dev_ref": dev_ref_df.iloc[0].to_dict(),
        "neural_fusion_comparison": neural_notes,
        "all_dev_ref": dev_ref_df[
            ["model_id", "fusion_type", "text_rep", "n_samples", "f1", "roc_auc", "pr_auc", "balanced_accuracy"]
        ].to_dict(orient="records"),
        "all_dev_asr": metrics_df[metrics_df["condition"] == "dev_asr"][
            ["model_id", "fusion_type", "text_rep", "n_samples", "f1", "roc_auc", "pr_auc", "balanced_accuracy"]
        ].to_dict(orient="records"),
    }
    with open(OUT_DIR / "classification_fusion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Classification Fusion Summary (Train OOF, Dev Ref, Dev ASR) ===")
    cols = ["model_id", "condition", "n_samples", "f1", "roc_auc", "pr_auc", "balanced_accuracy", "precision", "recall"]
    print(metrics_df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nNeural Fusion Notes:")
    for k, v in neural_notes.items():
        print(f"  [{k}] {v['reason']}")


if __name__ == "__main__":
    main()
