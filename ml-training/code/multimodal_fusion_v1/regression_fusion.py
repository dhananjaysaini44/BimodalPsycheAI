"""
Multimodal Regression Fusion Pipeline (Phase 23 - Stage 3B).

Evaluates Early Fusion (Ridge, RBF SVR), Late Fusion (Convex Blend, Nested Ridge Meta-Learner),
and an optional Compact Dual-Branch CCC-Loss MLP on E-DAIC Train (N=163, 5-fold reg_fold CV)
and Dev (N=56, Reference & ASR transcripts).

Strict Guardrails:
- Never loads or touches official Test participants (N=56).
- Uses canonical_train_folds_163.csv (`reg_fold`, seed=42).
- Fits all scalers, models, and meta-learners strictly on Train / Train OOF.
- Never clips continuous PHQ_Score predictions to [0, 24].
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# Add ml-training/code to sys.path so utils.metrics resolves cleanly
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.metrics import compute_regression_metrics  # noqa: E402

SEED = 42
N_BOOTSTRAP = 1000

RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 500.0, 1000.0, 5000.0]
SVR_CS = [0.1, 1.0, 5.0, 10.0, 50.0]
SVR_EPSILONS = [0.1, 0.5, 1.0]
CONVEX_WEIGHTS = [round(float(w), 2) for w in np.linspace(0.0, 1.0, 21)]


def set_deterministic_seed(seed: int = SEED) -> None:
    """Set deterministic seeds for numpy and torch."""
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def compute_full_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    with_bootstrap: bool = False,
    seed: int = SEED,
) -> Dict[str, Any]:
    """
    Compute CCC, RMSE, MAE, R2, Pearson r, and spread ratio (ddof=1).
    Optionally compute 1,000-resample bootstrap 95% CIs for CCC and RMSE.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    reg = compute_regression_metrics(y_true, y_pred)

    # Pearson r
    if np.std(y_true, ddof=1) <= 1e-12 or np.std(y_pred, ddof=1) <= 1e-12:
        r_val = 0.0
    else:
        r_val = float(pearsonr(y_true, y_pred)[0])

    # Prediction spread ratio using sample std (ddof=1)
    std_true = float(np.std(y_true, ddof=1))
    std_pred = float(np.std(y_pred, ddof=1))
    spread_ratio = float(std_pred / std_true) if std_true > 1e-12 else 0.0

    ccc_ci_low, ccc_ci_high = np.nan, np.nan
    rmse_ci_low, rmse_ci_high = np.nan, np.nan

    if with_bootstrap:
        rng = np.random.default_rng(seed)
        n = len(y_true)
        ccc_samples = np.empty(N_BOOTSTRAP, dtype=np.float64)
        rmse_samples = np.empty(N_BOOTSTRAP, dtype=np.float64)
        for i in range(N_BOOTSTRAP):
            idx = rng.integers(0, n, size=n)
            m = compute_regression_metrics(y_true[idx], y_pred[idx])
            ccc_samples[i] = m.ccc
            rmse_samples[i] = m.rmse
        ccc_ci_low = float(np.percentile(ccc_samples, 2.5))
        ccc_ci_high = float(np.percentile(ccc_samples, 97.5))
        rmse_ci_low = float(np.percentile(rmse_samples, 2.5))
        rmse_ci_high = float(np.percentile(rmse_samples, 97.5))

    return {
        "ccc": float(reg.ccc),
        "rmse": float(reg.rmse),
        "mae": float(reg.mae),
        "r2": float(reg.r2),
        "pearson_r": r_val,
        "spread_ratio": spread_ratio,
        "ccc_ci_low": ccc_ci_low,
        "ccc_ci_high": ccc_ci_high,
        "rmse_ci_low": rmse_ci_low,
        "rmse_ci_high": rmse_ci_high,
    }


def _better_score(cand_ccc: float, cand_rmse: float, best_ccc: float, best_rmse: float) -> bool:
    """Maximize CCC; tie-break by lowest RMSE."""
    if cand_ccc > best_ccc + 1e-12:
        return True
    if abs(cand_ccc - best_ccc) <= 1e-12 and cand_rmse < best_rmse:
        return True
    return False


def load_aligned_data(repo_root: Path) -> Dict[str, Any]:
    """Load Train (N=163) and Dev (N=56) labels, folds, features, and frozen unimodal predictions."""
    ds_dir = repo_root / "ml-training" / "dataset" / "multimodal_fusion_v1"
    text_ref_dir = repo_root / "ml-training" / "dataset" / "text_distilbert_v1" / "features"
    text_asr_dir = repo_root / "ml-training" / "dataset" / "asr_eval_v1" / "distilbert_features" / "dev"
    uf_dir = repo_root / "ml-training" / "outputs" / "multimodal_fusion_v1" / "unimodal_frozen"

    folds_df = pd.read_csv(ds_dir / "canonical_train_folds_163.csv")
    train_lbl = pd.read_csv(ds_dir / "train_labels_163.csv")
    dev_lbl = pd.read_csv(ds_dir / "dev_labels_56.csv")

    assert len(train_lbl) == 163, f"Expected 163 train rows, got {len(train_lbl)}"
    assert len(dev_lbl) == 56, f"Expected 56 dev rows, got {len(dev_lbl)}"
    assert np.array_equal(folds_df["Participant_ID"].values, train_lbl["Participant_ID"].values)

    train_pids = train_lbl["Participant_ID"].values.astype(np.int64)
    dev_pids = dev_lbl["Participant_ID"].values.astype(np.int64)
    y_train = train_lbl["PHQ_Score"].values.astype(np.float64)
    y_dev = dev_lbl["PHQ_Score"].values.astype(np.float64)
    reg_folds = folds_df["reg_fold"].values.astype(np.int64)

    # Audio features
    audio_features = {
        "audio_combined_124": {
            "train": np.load(ds_dir / "audio_combined_train.npy").astype(np.float64),
            "dev": np.load(ds_dir / "audio_combined_dev.npy").astype(np.float64),
        },
        "audio_egemaps_46": {
            "train": np.load(ds_dir / "audio_egemaps_train.npy").astype(np.float64),
            "dev": np.load(ds_dir / "audio_egemaps_dev.npy").astype(np.float64),
        },
    }

    # Text features (verify PID order matches train_pids / dev_pids)
    text_features: Dict[str, Dict[str, np.ndarray]] = {}
    for feat in ["whole__mean_std", "middle__mean"]:
        tr_pids = pd.read_csv(text_ref_dir / "train" / f"{feat}__pids.csv")["Participant_ID"].values
        dv_ref_pids = pd.read_csv(text_ref_dir / "dev" / f"{feat}__pids.csv")["Participant_ID"].values
        dv_asr_pids = pd.read_csv(text_asr_dir / f"{feat}__pids.csv")["Participant_ID"].values
        assert np.array_equal(tr_pids, train_pids), f"PID mismatch in train {feat}"
        assert np.array_equal(dv_ref_pids, dev_pids), f"PID mismatch in dev_ref {feat}"
        assert np.array_equal(dv_asr_pids, dev_pids), f"PID mismatch in dev_asr {feat}"

        text_features[feat] = {
            "train": np.load(text_ref_dir / "train" / f"{feat}.npy").astype(np.float64),
            "dev_ref": np.load(text_ref_dir / "dev" / f"{feat}.npy").astype(np.float64),
            "dev_asr": np.load(text_asr_dir / f"{feat}.npy").astype(np.float64),
        }

    # Frozen unimodal predictions
    def _load_uf(fname: str, expected_pids: np.ndarray) -> np.ndarray:
        df = pd.read_csv(uf_dir / fname)
        assert np.array_equal(df["Participant_ID"].values, expected_pids), f"PID mismatch in {fname}"
        return df["y_pred"].values.astype(np.float64)

    frozen_preds = {
        "audio_combined_ridge": {
            "rep": "audio_combined_124",
            "train_oof": _load_uf("reg__audio_combined_ridge__train_oof.csv", train_pids),
            "dev_ref": _load_uf("reg__audio_combined_ridge__dev_ref.csv", dev_pids),
            "dev_asr": _load_uf("reg__audio_combined_ridge__dev_ref.csv", dev_pids),
        },
        "audio_egemaps_xgboost": {
            "rep": "audio_egemaps_46",
            "train_oof": _load_uf("reg__audio_egemaps_xgboost__train_oof.csv", train_pids),
            "dev_ref": _load_uf("reg__audio_egemaps_xgboost__dev_ref.csv", dev_pids),
            "dev_asr": _load_uf("reg__audio_egemaps_xgboost__dev_ref.csv", dev_pids),
        },
        "text_whole_mean_std_ridge": {
            "rep": "whole__mean_std",
            "train_oof": _load_uf("reg__text_whole_mean_std_ridge__train_oof.csv", train_pids),
            "dev_ref": _load_uf("reg__text_whole_mean_std_ridge__dev_ref.csv", dev_pids),
            "dev_asr": _load_uf("reg__text_whole_mean_std_ridge__dev_asr.csv", dev_pids),
        },
        "text_middle_mean_ridge": {
            "rep": "middle__mean",
            "train_oof": _load_uf("reg__text_middle_mean_ridge__train_oof.csv", train_pids),
            "dev_ref": _load_uf("reg__text_middle_mean_ridge__dev_ref.csv", dev_pids),
            "dev_asr": _load_uf("reg__text_middle_mean_ridge__dev_asr.csv", dev_pids),
        },
    }

    return {
        "train_pids": train_pids,
        "dev_pids": dev_pids,
        "y_train": y_train,
        "y_dev": y_dev,
        "reg_folds": reg_folds,
        "audio_features": audio_features,
        "text_features": text_features,
        "frozen_preds": frozen_preds,
    }


def _scale_concat_blocks(
    X_a_tr: np.ndarray,
    X_t_tr: np.ndarray,
    X_a_ev: np.ndarray,
    X_t_ev: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit separate StandardScalers on audio and text training blocks and concatenate."""
    scaler_a = StandardScaler()
    scaler_t = StandardScaler()
    X_tr = np.hstack([scaler_a.fit_transform(X_a_tr), scaler_t.fit_transform(X_t_tr)])
    X_ev = np.hstack([scaler_a.transform(X_a_ev), scaler_t.transform(X_t_ev)])
    return X_tr, X_ev


def run_early_fusion(
    X_a_train: np.ndarray,
    X_a_dev: np.ndarray,
    X_t_train: np.ndarray,
    X_t_dev_ref: np.ndarray,
    X_t_dev_asr: np.ndarray,
    y_train: np.ndarray,
    reg_folds: np.ndarray,
    model_type: str,
) -> Dict[str, Any]:
    """
    Run Early Fusion (Ridge or RBF SVR) with per-fold block StandardScaling.
    Tunes hyperparameters strictly on Train 5-fold OOF maximizing CCC (tie-break lowest RMSE).
    """
    unique_folds = sorted(np.unique(reg_folds).tolist())

    # Precompute fold-scaled matrices so grid search is fast and strictly leakage-free
    fold_matrices: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for f in unique_folds:
        tr_mask = reg_folds != f
        va_mask = reg_folds == f
        X_tr_f, X_va_f = _scale_concat_blocks(
            X_a_train[tr_mask], X_t_train[tr_mask], X_a_train[va_mask], X_t_train[va_mask]
        )
        fold_matrices.append((tr_mask, va_mask, X_tr_f, X_va_f))

    best_ccc = -np.inf
    best_rmse = np.inf
    best_params: Dict[str, Any] = {}
    best_oof = np.zeros_like(y_train)

    if model_type == "ridge":
        param_grid = [{"alpha": a} for a in RIDGE_ALPHAS]
    elif model_type == "svr":
        param_grid = [{"C": c, "epsilon": eps} for c in SVR_CS for eps in SVR_EPSILONS]
    else:
        raise ValueError(f"Unknown early fusion model_type: {model_type}")

    for params in param_grid:
        oof_pred = np.zeros_like(y_train)
        for tr_mask, va_mask, X_tr_f, X_va_f in fold_matrices:
            if model_type == "ridge":
                est = Ridge(alpha=params["alpha"], random_state=SEED)
            else:
                est = SVR(kernel="rbf", C=params["C"], epsilon=params["epsilon"])
            est.fit(X_tr_f, y_train[tr_mask])
            oof_pred[va_mask] = est.predict(X_va_f)

        m = compute_regression_metrics(y_train, oof_pred)
        if _better_score(m.ccc, m.rmse, best_ccc, best_rmse):
            best_ccc = m.ccc
            best_rmse = m.rmse
            best_params = params
            best_oof = oof_pred

    # Fit winning hyperparameters on full Train (163) and predict Dev Ref & Dev ASR
    scaler_a_full = StandardScaler()
    scaler_t_full = StandardScaler()
    X_tr_full = np.hstack([scaler_a_full.fit_transform(X_a_train), scaler_t_full.fit_transform(X_t_train)])
    X_a_dev_std = scaler_a_full.transform(X_a_dev)
    X_dev_ref = np.hstack([X_a_dev_std, scaler_t_full.transform(X_t_dev_ref)])
    X_dev_asr = np.hstack([X_a_dev_std, scaler_t_full.transform(X_t_dev_asr)])

    if model_type == "ridge":
        final_est = Ridge(alpha=best_params["alpha"], random_state=SEED)
    else:
        final_est = SVR(kernel="rbf", C=best_params["C"], epsilon=best_params["epsilon"])
    final_est.fit(X_tr_full, y_train)

    return {
        "selected_params": best_params,
        "train_oof": best_oof,
        "dev_ref": final_est.predict(X_dev_ref),
        "dev_asr": final_est.predict(X_dev_asr),
    }


def run_convex_blend(
    y_a_oof: np.ndarray,
    y_t_oof: np.ndarray,
    y_a_dev: np.ndarray,
    y_t_dev_ref: np.ndarray,
    y_t_dev_asr: np.ndarray,
    y_train: np.ndarray,
) -> Dict[str, Any]:
    """Convex blend y_fuse = w * y_audio + (1 - w) * y_text tuned on Train OOF CCC."""
    best_ccc = -np.inf
    best_rmse = np.inf
    best_w = 0.5
    best_oof = np.zeros_like(y_train)

    for w in CONVEX_WEIGHTS:
        oof = w * y_a_oof + (1.0 - w) * y_t_oof
        m = compute_regression_metrics(y_train, oof)
        if _better_score(m.ccc, m.rmse, best_ccc, best_rmse):
            best_ccc = m.ccc
            best_rmse = m.rmse
            best_w = w
            best_oof = oof

    return {
        "selected_params": {"w_audio": best_w, "w_text": round(1.0 - best_w, 2)},
        "train_oof": best_oof,
        "dev_ref": best_w * y_a_dev + (1.0 - best_w) * y_t_dev_ref,
        "dev_asr": best_w * y_a_dev + (1.0 - best_w) * y_t_dev_asr,
    }


def _tune_ridge_alpha_cv(X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> float:
    """Tune Ridge alpha via CV on (X, y) maximizing CCC (tie-break lowest RMSE)."""
    best_ccc = -np.inf
    best_rmse = np.inf
    best_alpha = 1.0
    unique_folds = sorted(np.unique(folds).tolist())

    for alpha in RIDGE_ALPHAS:
        oof = np.zeros_like(y)
        for f in unique_folds:
            tr_mask = folds != f
            va_mask = folds == f
            est = Ridge(alpha=alpha, random_state=SEED)
            est.fit(X[tr_mask], y[tr_mask])
            oof[va_mask] = est.predict(X[va_mask])
        m = compute_regression_metrics(y, oof)
        if _better_score(m.ccc, m.rmse, best_ccc, best_rmse):
            best_ccc = m.ccc
            best_rmse = m.rmse
            best_alpha = alpha

    return best_alpha


def run_ridge_meta(
    y_a_oof: np.ndarray,
    y_t_oof: np.ndarray,
    y_a_dev: np.ndarray,
    y_t_dev_ref: np.ndarray,
    y_t_dev_asr: np.ndarray,
    y_train: np.ndarray,
    reg_folds: np.ndarray,
) -> Dict[str, Any]:
    """
    Late-fusion Ridge meta-learner on [y_audio, y_text].
    Uses nested 5-fold OOF on Train so Train OOF is strictly unbiased.
    """
    X_meta_train = np.column_stack([y_a_oof, y_t_oof])
    X_meta_dev_ref = np.column_stack([y_a_dev, y_t_dev_ref])
    X_meta_dev_asr = np.column_stack([y_a_dev, y_t_dev_asr])

    unique_folds = sorted(np.unique(reg_folds).tolist())
    nested_oof = np.zeros_like(y_train)
    outer_alphas: List[float] = []

    for f in unique_folds:
        tr_mask = reg_folds != f
        va_mask = reg_folds == f
        inner_kf = KFold(n_splits=4, shuffle=True, random_state=SEED)
        inner_folds = np.zeros(int(tr_mask.sum()), dtype=np.int64)
        for idx_f, (_, val_i) in enumerate(inner_kf.split(X_meta_train[tr_mask])):
            inner_folds[val_i] = idx_f

        best_inner_alpha = _tune_ridge_alpha_cv(X_meta_train[tr_mask], y_train[tr_mask], inner_folds)
        outer_alphas.append(best_inner_alpha)
        est = Ridge(alpha=best_inner_alpha, random_state=SEED)
        est.fit(X_meta_train[tr_mask], y_train[tr_mask])
        nested_oof[va_mask] = est.predict(X_meta_train[va_mask])

    # Tune final alpha on full 5-fold reg_folds for Dev inference
    best_full_alpha = _tune_ridge_alpha_cv(X_meta_train, y_train, reg_folds)
    final_est = Ridge(alpha=best_full_alpha, random_state=SEED)
    final_est.fit(X_meta_train, y_train)

    return {
        "selected_params": {
            "alpha_full": best_full_alpha,
            "nested_outer_alphas": outer_alphas,
        },
        "train_oof": nested_oof,
        "dev_ref": final_est.predict(X_meta_dev_ref),
        "dev_asr": final_est.predict(X_meta_dev_asr),
    }


def evaluate_optional_ccc_mlp(
    X_a_train: np.ndarray,
    X_t_train: np.ndarray,
    y_train: np.ndarray,
    reg_folds: np.ndarray,
) -> Optional[float]:
    """
    Evaluate a compact dual-branch CCC-Loss MLP on CPU (seed=42) via 5-fold OOF.
    Returns Train OOF CCC (or None if torch unavailable).
    """
    try:
        import torch
        import torch.nn as nn
    except Exception:
        return None

    class CompactDualBranchMLP(nn.Module):
        def __init__(self, d_a: int, d_t: int) -> None:
            super().__init__()
            self.audio_net = nn.Sequential(
                nn.Linear(d_a, 32),
                nn.LayerNorm(32),
                nn.ReLU(),
                nn.Dropout(0.3),
            )
            self.text_net = nn.Sequential(
                nn.Linear(d_t, 32),
                nn.LayerNorm(32),
                nn.ReLU(),
                nn.Dropout(0.3),
            )
            self.head = nn.Sequential(
                nn.Linear(64, 16),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(16, 1),
            )

        def forward(self, xa: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
            ha = self.audio_net(xa)
            ht = self.text_net(xt)
            return self.head(torch.cat([ha, ht], dim=1)).squeeze(-1)

    def ccc_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        mean_t = torch.mean(y_true)
        mean_p = torch.mean(y_pred)
        var_t = torch.var(y_true, unbiased=False)
        var_p = torch.var(y_pred, unbiased=False)
        cov = torch.mean((y_true - mean_t) * (y_pred - mean_p))
        ccc = (2.0 * cov) / (var_t + var_p + (mean_t - mean_p) ** 2 + 1e-8)
        return 1.0 - ccc

    set_deterministic_seed(SEED)
    device = torch.device("cpu")
    unique_folds = sorted(np.unique(reg_folds).tolist())
    oof_pred = np.zeros_like(y_train)

    for f in unique_folds:
        torch.manual_seed(SEED + int(f))
        tr_mask = reg_folds != f
        va_mask = reg_folds == f

        sc_a = StandardScaler()
        sc_t = StandardScaler()
        xa_tr = torch.tensor(sc_a.fit_transform(X_a_train[tr_mask]), dtype=torch.float32, device=device)
        xt_tr = torch.tensor(sc_t.fit_transform(X_t_train[tr_mask]), dtype=torch.float32, device=device)
        y_tr_t = torch.tensor(y_train[tr_mask], dtype=torch.float32, device=device)

        xa_va = torch.tensor(sc_a.transform(X_a_train[va_mask]), dtype=torch.float32, device=device)
        xt_va = torch.tensor(sc_t.transform(X_t_train[va_mask]), dtype=torch.float32, device=device)

        model = CompactDualBranchMLP(X_a_train.shape[1], X_t_train.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

        model.train()
        for _ in range(80):
            opt.zero_grad()
            pred = model(xa_tr, xt_tr)
            loss = ccc_loss(pred, y_tr_t)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            oof_pred[va_mask] = model(xa_va, xt_va).cpu().numpy()

    return float(compute_regression_metrics(y_train, oof_pred).ccc)


def save_predictions(
    pred_dir: Path,
    model_id: str,
    split: str,
    pids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    """Save per-model prediction CSV with Participant_ID, y_true, y_pred."""
    df = pd.DataFrame({
        "Participant_ID": pids.astype(np.int64),
        "y_true": y_true.astype(np.float64),
        "y_pred": y_pred.astype(np.float64),
    })
    df.to_csv(pred_dir / f"pred__{model_id}__{split}.csv", index=False)


def main() -> None:
    set_deterministic_seed(SEED)
    repo_root = Path(__file__).resolve().parents[3]
    out_dir = repo_root / "ml-training" / "outputs" / "multimodal_fusion_v1" / "regression"
    pred_dir = out_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    data = load_aligned_data(repo_root)
    train_pids = data["train_pids"]
    dev_pids = data["dev_pids"]
    y_train = data["y_train"]
    y_dev = data["y_dev"]
    reg_folds = data["reg_folds"]

    rows: List[Dict[str, Any]] = []

    def _record_model(
        model_id: str,
        fusion_type: str,
        audio_rep: str,
        text_rep: str,
        res: Dict[str, Any],
    ) -> None:
        params_str = json.dumps(res["selected_params"], sort_keys=True)
        for cond, pids, yt, yp, do_boot in [
            ("train_oof", train_pids, y_train, res["train_oof"], False),
            ("dev_ref", dev_pids, y_dev, res["dev_ref"], True),
            ("dev_asr", dev_pids, y_dev, res["dev_asr"], True),
        ]:
            save_predictions(pred_dir, model_id, cond, pids, yt, yp)
            m = compute_full_metrics(yt, yp, with_bootstrap=do_boot, seed=SEED)
            rows.append({
                "model_id": model_id,
                "fusion_type": fusion_type,
                "audio_rep": audio_rep,
                "text_rep": text_rep,
                "condition": cond,
                "n_samples": int(len(yt)),
                "selected_params": params_str,
                **m,
            })

    # 1. Early Fusion (audio_combined_124 + {whole__mean_std, middle__mean})
    for text_rep in ["whole__mean_std", "middle__mean"]:
        text_short = text_rep.replace("__", "_")
        xa_tr = data["audio_features"]["audio_combined_124"]["train"]
        xa_dv = data["audio_features"]["audio_combined_124"]["dev"]
        xt_tr = data["text_features"][text_rep]["train"]
        xt_dv_ref = data["text_features"][text_rep]["dev_ref"]
        xt_dv_asr = data["text_features"][text_rep]["dev_asr"]

        for mtype in ["ridge", "svr"]:
            res = run_early_fusion(xa_tr, xa_dv, xt_tr, xt_dv_ref, xt_dv_asr, y_train, reg_folds, mtype)
            mid = f"early_{mtype}__audio_combined_124__{text_short}"
            _record_model(mid, f"early_{mtype}", "audio_combined_124", text_rep, res)

    # 2. Late Fusion (4 pairs x {convex_blend, ridge_meta})
    audio_models = ["audio_combined_ridge", "audio_egemaps_xgboost"]
    text_models = ["text_whole_mean_std_ridge", "text_middle_mean_ridge"]

    for am in audio_models:
        for tm in text_models:
            a_info = data["frozen_preds"][am]
            t_info = data["frozen_preds"][tm]

            res_cb = run_convex_blend(
                a_info["train_oof"], t_info["train_oof"],
                a_info["dev_ref"], t_info["dev_ref"], t_info["dev_asr"],
                y_train,
            )
            _record_model(
                f"late_convex__{am}__{tm}",
                "late_convex_blend",
                a_info["rep"],
                t_info["rep"],
                res_cb,
            )

            res_rm = run_ridge_meta(
                a_info["train_oof"], t_info["train_oof"],
                a_info["dev_ref"], t_info["dev_ref"], t_info["dev_asr"],
                y_train, reg_folds,
            )
            _record_model(
                f"late_ridge_meta__{am}__{tm}",
                "late_ridge_meta",
                a_info["rep"],
                t_info["rep"],
                res_rm,
            )

    metrics_df = pd.DataFrame(rows)

    # Best classical fusion on Train OOF CCC
    oof_df = metrics_df[metrics_df["condition"] == "train_oof"].sort_values(
        by=["ccc", "rmse"], ascending=[False, True]
    )
    best_classical_oof_row = oof_df.iloc[0]
    best_classical_oof_ccc = float(best_classical_oof_row["ccc"])

    # 3. Optional Compact CCC-Loss MLP check
    mlp_results: Dict[str, Any] = {}
    for text_rep in ["whole__mean_std", "middle__mean"]:
        mlp_ccc = evaluate_optional_ccc_mlp(
            data["audio_features"]["audio_combined_124"]["train"],
            data["text_features"][text_rep]["train"],
            y_train,
            reg_folds,
        )
        mlp_results[f"audio_combined_124__{text_rep}"] = mlp_ccc

    best_mlp_ccc = max(v for v in mlp_results.values() if v is not None) if mlp_results else None
    mlp_selected = bool(best_mlp_ccc is not None and best_mlp_ccc > best_classical_oof_ccc)

    # Save metrics CSV
    metrics_df.to_csv(out_dir / "regression_fusion_metrics.csv", index=False)

    # Build summary JSON
    dev_ref_df = metrics_df[metrics_df["condition"] == "dev_ref"].sort_values(
        by=["ccc", "rmse"], ascending=[False, True]
    )
    dev_asr_df = metrics_df[metrics_df["condition"] == "dev_asr"].sort_values(
        by=["ccc", "rmse"], ascending=[False, True]
    )

    def _row_summary(r: pd.Series) -> Dict[str, Any]:
        return {
            "model_id": r["model_id"],
            "fusion_type": r["fusion_type"],
            "audio_rep": r["audio_rep"],
            "text_rep": r["text_rep"],
            "selected_params": json.loads(r["selected_params"]),
            "ccc": round(float(r["ccc"]), 6),
            "rmse": round(float(r["rmse"]), 6),
            "mae": round(float(r["mae"]), 6),
            "r2": round(float(r["r2"]), 6),
            "pearson_r": round(float(r["pearson_r"]), 6),
            "spread_ratio": round(float(r["spread_ratio"]), 6),
        }

    summary = {
        "seed": SEED,
        "spread_ratio_definition": "std(y_pred, ddof=1) / std(y_true, ddof=1)",
        "clipping_applied": False,
        "n_models_evaluated": int(metrics_df["model_id"].nunique()),
        "best_by_train_oof_ccc": _row_summary(best_classical_oof_row),
        "best_by_dev_ref_ccc": _row_summary(dev_ref_df.iloc[0]),
        "best_by_dev_asr_ccc": _row_summary(dev_asr_df.iloc[0]),
        "optional_ccc_mlp": {
            "evaluated": True,
            "selected": mlp_selected,
            "train_oof_ccc_by_pair": mlp_results,
            "best_mlp_train_oof_ccc": best_mlp_ccc,
            "best_classical_train_oof_ccc": best_classical_oof_ccc,
            "reason": (
                "Selected: beat best classical fusion on Train OOF CCC."
                if mlp_selected
                else "Not selected: did not beat best classical fusion on Train OOF CCC."
            ),
        },
    }

    with open(out_dir / "regression_fusion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Print concise summary table
    print("=== Regression Fusion Summary (Sorted by Train OOF CCC) ===")
    piv = metrics_df.pivot(index="model_id", columns="condition", values=["ccc", "rmse", "spread_ratio"])
    summary_tbl = pd.DataFrame({
        "oof_ccc": piv[("ccc", "train_oof")],
        "oof_rmse": piv[("rmse", "train_oof")],
        "dev_ref_ccc": piv[("ccc", "dev_ref")],
        "dev_ref_rmse": piv[("rmse", "dev_ref")],
        "dev_asr_ccc": piv[("ccc", "dev_asr")],
        "dev_asr_rmse": piv[("rmse", "dev_asr")],
        "dev_ref_spread": piv[("spread_ratio", "dev_ref")],
    }).sort_values(by="oof_ccc", ascending=False)
    print(summary_tbl.round(4).to_string())
    print("\nOptional Compact CCC-Loss MLP Train OOF CCC:", mlp_results)
    print(f"MLP Selected: {mlp_selected} (Best Classical Train OOF CCC: {best_classical_oof_ccc:.4f})")


if __name__ == "__main__":
    main()
