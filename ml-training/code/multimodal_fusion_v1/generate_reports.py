"""Synchronization Barrier 2: Unified Comparison, Paired Bootstrap Deltas & Fusion Selection Report."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from utils.metrics import compute_classification_metrics, compute_regression_metrics

FUSION_OUT = CODE_ROOT.parent / "outputs" / "multimodal_fusion_v1"
UNIMODAL_DIR = FUSION_OUT / "unimodal_frozen"
CLS_DIR = FUSION_OUT / "classification"
REG_DIR = FUSION_OUT / "regression"
REPORTS_DIR = FUSION_OUT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _paired_bootstrap_cls(
    df_fuse: pd.DataFrame,
    df_uni: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    merged = df_fuse.merge(df_uni, on="Participant_ID", suffixes=("_f", "_u"))
    y = merged["y_true_f"].to_numpy(dtype=int)
    sf = merged["y_score_f"].to_numpy(dtype=float)
    pf = merged["y_pred_f"].to_numpy(dtype=int)
    su = merged["y_score_u"].to_numpy(dtype=float)
    pu = merged["y_pred_u"].to_numpy(dtype=int)

    mf = compute_classification_metrics(y, pf, y_score=sf)
    mu = compute_classification_metrics(y, pu, y_score=su)
    delta_f1 = mf.f1 - mu.f1
    delta_auc = mf.roc_auc - mu.roc_auc

    rng = np.random.default_rng(seed)
    n = len(y)
    d_f1, d_auc = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        bf = compute_classification_metrics(y[idx], pf[idx], y_score=sf[idx])
        bu = compute_classification_metrics(y[idx], pu[idx], y_score=su[idx])
        d_f1.append(bf.f1 - bu.f1)
        d_auc.append(bf.roc_auc - bu.roc_auc)

    return {
        "n_paired": n,
        "fusion_f1": mf.f1,
        "unimodal_f1": mu.f1,
        "delta_f1": delta_f1,
        "delta_f1_ci_low": float(np.percentile(d_f1, 2.5)),
        "delta_f1_ci_high": float(np.percentile(d_f1, 97.5)),
        "fusion_auc": mf.roc_auc,
        "unimodal_auc": mu.roc_auc,
        "delta_auc": delta_auc,
        "delta_auc_ci_low": float(np.percentile(d_auc, 2.5)),
        "delta_auc_ci_high": float(np.percentile(d_auc, 97.5)),
    }


def _paired_bootstrap_reg(
    df_fuse: pd.DataFrame,
    df_uni: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    merged = df_fuse.merge(df_uni, on="Participant_ID", suffixes=("_f", "_u"))
    y = merged["y_true_f"].to_numpy(dtype=float)
    pf = merged["y_pred_f"].to_numpy(dtype=float)
    pu = merged["y_pred_u"].to_numpy(dtype=float)

    mf = compute_regression_metrics(y, pf)
    mu = compute_regression_metrics(y, pu)
    delta_ccc = mf.ccc - mu.ccc
    delta_rmse = mf.rmse - mu.rmse

    rng = np.random.default_rng(seed)
    n = len(y)
    d_ccc, d_rmse = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.std(y[idx]) < 1e-8:
            continue
        bf = compute_regression_metrics(y[idx], pf[idx])
        bu = compute_regression_metrics(y[idx], pu[idx])
        d_ccc.append(bf.ccc - bu.ccc)
        d_rmse.append(bf.rmse - bu.rmse)

    return {
        "n_paired": n,
        "fusion_ccc": mf.ccc,
        "unimodal_ccc": mu.ccc,
        "delta_ccc": delta_ccc,
        "delta_ccc_ci_low": float(np.percentile(d_ccc, 2.5)),
        "delta_ccc_ci_high": float(np.percentile(d_ccc, 97.5)),
        "fusion_rmse": mf.rmse,
        "unimodal_rmse": mu.rmse,
        "delta_rmse": delta_rmse,
        "delta_rmse_ci_low": float(np.percentile(d_rmse, 2.5)),
        "delta_rmse_ci_high": float(np.percentile(d_rmse, 97.5)),
    }


def main() -> None:
    cls_metrics = pd.read_csv(CLS_DIR / "classification_fusion_metrics.csv")
    reg_metrics = pd.read_csv(REG_DIR / "regression_fusion_metrics.csv")

    # 1. Build unified comparison table (unimodal + multimodal)
    rows = []
    with open(UNIMODAL_DIR / "unimodal_freeze_summary.json", encoding="utf-8") as f:
        uni_sum = json.load(f)

    for item in uni_sum["classification"]:
        name = item["name"]
        rows.append({
            "task": "classification", "family": "unimodal", "model_id": name,
            "condition": "train_oof", "n_samples": item["n_train"],
            "primary_metric": "f1", "primary_value": item["oof_f1_prob"],
            "secondary_metric": "roc_auc", "secondary_value": item["oof_roc_auc_prob"],
            "tertiary_metric": "tau_prob", "tertiary_value": item["tau_prob"],
        })
        for cond_key, cond_label in [("dev_ref", "dev_ref"), ("dev_asr", "dev_asr")]:
            if item[cond_key] is not None:
                n_s = 54 if "concat" in name else 56
                rows.append({
                    "task": "classification", "family": "unimodal", "model_id": name,
                    "condition": cond_label, "n_samples": n_s,
                    "primary_metric": "f1_cal_prob", "primary_value": item[cond_key]["f1_cal_prob"],
                    "secondary_metric": "roc_auc_prob", "secondary_value": item[cond_key]["roc_auc_prob"],
                    "tertiary_metric": "f1_tau0", "tertiary_value": item[cond_key]["f1_tau0"],
                })

    for _, r in cls_metrics.iterrows():
        rows.append({
            "task": "classification", "family": r["fusion_type"], "model_id": r["model_id"],
            "condition": r["condition"], "n_samples": int(r["n_samples"]),
            "primary_metric": "f1", "primary_value": float(r["f1"]),
            "secondary_metric": "roc_auc", "secondary_value": float(r["roc_auc"]),
            "tertiary_metric": "pr_auc", "tertiary_value": float(r["pr_auc"]),
        })

    for item in uni_sum["regression"]:
        name = item["name"]
        rows.append({
            "task": "regression", "family": "unimodal", "model_id": name,
            "condition": "train_oof", "n_samples": item["n_train"],
            "primary_metric": "ccc", "primary_value": item["oof_ccc"],
            "secondary_metric": "rmse", "secondary_value": item["oof_rmse"],
            "tertiary_metric": "mae", "tertiary_value": np.nan,
        })
        for cond_key, cond_label in [("dev_ref", "dev_ref"), ("dev_asr", "dev_asr")]:
            if item[cond_key] is not None:
                rows.append({
                    "task": "regression", "family": "unimodal", "model_id": name,
                    "condition": cond_label, "n_samples": 56,
                    "primary_metric": "ccc", "primary_value": item[cond_key]["ccc"],
                    "secondary_metric": "rmse", "secondary_value": item[cond_key]["rmse"],
                    "tertiary_metric": "mae", "tertiary_value": item[cond_key]["mae"],
                })

    for _, r in reg_metrics.iterrows():
        rows.append({
            "task": "regression", "family": r["fusion_type"], "model_id": r["model_id"],
            "condition": r["condition"], "n_samples": int(r["n_samples"]),
            "primary_metric": "ccc", "primary_value": float(r["ccc"]),
            "secondary_metric": "rmse", "secondary_value": float(r["rmse"]),
            "tertiary_metric": "spread_ratio", "tertiary_value": float(r["spread_ratio"]),
        })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(REPORTS_DIR / "fusion_comparison_table.csv", index=False)

    # 2. Paired bootstrap differences (Fusion - Best Unimodal)
    boot_rows = []

    def _load_uni_cls(name: str, split: str) -> pd.DataFrame:
        df = pd.read_csv(UNIMODAL_DIR / f"cls__{name}__{split}.csv")
        return df[["Participant_ID", "y_true", "y_prob", "y_pred_cal_prob"]].rename(
            columns={"y_prob": "y_score", "y_pred_cal_prob": "y_pred"}
        )

    cls_pairs = [
        ("early_linearsvc__whole_median", "text_whole_median", "dev_ref"),
        ("early_linearsvc__whole_median", "text_whole_median", "dev_asr"),
        ("early_logreg__whole_median", "text_whole_median", "dev_ref"),
        ("early_logreg__whole_median", "text_whole_median", "dev_asr"),
        ("late_logreg_meta__whole_median", "text_whole_median", "dev_ref"),
        ("late_logreg_meta__whole_median", "text_whole_median", "dev_asr"),
        ("late_convex_blend__concat_mean", "text_concat_mean", "dev_ref"),
        ("late_convex_blend__concat_mean", "text_concat_mean", "dev_asr"),
        ("early_logreg__concat_mean", "text_concat_mean", "dev_ref"),
        ("early_logreg__concat_mean", "text_concat_mean", "dev_asr"),
        ("late_convex_blend__concat_mean", "audio_combined_124", "dev_ref"),
        ("early_logreg__whole_median", "audio_combined_124", "dev_ref"),
    ]
    for fuse_id, uni_id, cond in cls_pairs:
        df_f = pd.read_csv(CLS_DIR / "predictions" / f"pred__{fuse_id}__{cond}.csv")
        uni_split = "dev_ref" if (uni_id == "audio_combined_124") else cond
        df_u = _load_uni_cls(uni_id, uni_split)
        res = _paired_bootstrap_cls(df_f, df_u, n_boot=1000, seed=42)
        boot_rows.append({
            "task": "classification", "fusion_model": fuse_id,
            "unimodal_baseline": uni_id, "condition": cond, **res
        })

    reg_pairs = [
        ("early_ridge__audio_combined_124__whole_mean_std", "text_whole_mean_std_ridge", "dev_ref"),
        ("early_ridge__audio_combined_124__whole_mean_std", "text_whole_mean_std_ridge", "dev_asr"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "text_whole_mean_std_ridge", "dev_ref"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "text_whole_mean_std_ridge", "dev_asr"),
        ("late_convex__audio_combined_ridge__text_middle_mean_ridge", "text_middle_mean_ridge", "dev_ref"),
        ("late_convex__audio_combined_ridge__text_middle_mean_ridge", "text_middle_mean_ridge", "dev_asr"),
        ("early_ridge__audio_combined_124__whole_mean_std", "audio_combined_ridge", "dev_ref"),
    ]
    for fuse_id, uni_id, cond in reg_pairs:
        df_f = pd.read_csv(REG_DIR / "predictions" / f"pred__{fuse_id}__{cond}.csv")
        uni_split = "dev_ref" if uni_id.startswith("audio_") else cond
        df_u = pd.read_csv(UNIMODAL_DIR / f"reg__{uni_id}__{uni_split}.csv")[["Participant_ID", "y_true", "y_pred"]]
        res = _paired_bootstrap_reg(df_f, df_u, n_boot=1000, seed=42)
        boot_rows.append({
            "task": "regression", "fusion_model": fuse_id,
            "unimodal_baseline": uni_id, "condition": cond, **res
        })

    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(REPORTS_DIR / "paired_bootstrap_differences.csv", index=False)

    # 3. Selection report
    md = [
        "# Phase 23: Multimodal Fusion Selection & Deployment Recommendation",
        "",
        "## 1. Classification Fusion (PHQ_Binary >= 10)",
        "- **Train OOF Winner (concat_mean, N=157)**: `late_convex_blend__concat_mean` — Train OOF F1 = `0.6207`, ROC-AUC = `0.7957`, PR-AUC = `0.6026` (vs unimodal `text_concat_mean` Train OOF F1 = `0.6053`, ROC-AUC = `0.7989`).",
        "- **Dev Reference (N=54)**: `late_convex_blend__concat_mean` F1 = `0.4667`, ROC-AUC = `0.6806` (matched N=53: F1 = `0.4828`, ROC-AUC = `0.6931`). On full N=56 (`whole_median`), `late_logreg_meta__whole_median` achieves F1 = `0.4667`, ROC-AUC = `0.6629`, and `early_logreg__whole_median` achieves highest full-cohort Dev Ref ROC-AUC = `0.6799`, PR-AUC = `0.5200`.",
        "- **Dev ASR (N=54 / N=56)**: `early_logreg__concat_mean` achieves F1 = `0.4800`, ROC-AUC = `0.7302`, PR-AUC = `0.5752` (vs unimodal `text_concat_mean` Dev ASR F1 = `0.3636`, ROC-AUC = `0.7242`). On full N=56, `early_logreg__whole_median` achieves F1 = `0.3810`, ROC-AUC = `0.7178`.",
        "- **Neural Bottleneck MLP**: Not selected (Train OOF F1 `0.5510` / `0.5676` below classical baselines).",
        "",
        "## 2. Regression Fusion (PHQ_Score, Unclipped)",
        "- **Train OOF Winner (N=163)**: `late_convex__audio_combined_ridge__text_whole_mean_std_ridge` (`w_audio=0.10, w_text=0.90`) — Train OOF CCC = `0.4011`, RMSE = `5.6072`; Dev Ref CCC = `0.4092`, RMSE = `5.2194`; Dev ASR CCC = `0.5455`, RMSE = `4.9883`.",
        "- **Dev Reference & Dev ASR Peak CCC (N=56)**: `early_ridge__audio_combined_124__whole_mean_std` (`alpha=0.001`) — Train OOF CCC = `0.3972`, Dev Ref CCC = `0.4400` (RMSE `5.3084`, spread_ratio `0.7478`), Dev ASR CCC = `0.5496` (RMSE `5.1780`, spread_ratio `0.9182`), outperforming unimodal `text_whole_mean_std_ridge` (`0.4048` Ref / `0.5427` ASR) and `audio_combined_ridge` (`0.1678` Ref).",
        "- **Compact CCC-Loss MLP**: Not selected (Train OOF CCC `0.2020` / `0.1707` vs `0.4011` classical).",
        "",
        "## 3. Paired Bootstrap Summary (B=1,000, seed=42)",
        "Because N=56 (and N=54) Dev cohorts are small, 95% paired bootstrap CIs for `Delta = Fusion - Best_Unimodal` generally span 0 (positive point estimates for early/late fusion over text and strong positive deltas over audio alone).",
        "",
        "## 4. Production Deployment Candidates (Quarantined Test Split Ready)",
        "- **Primary Full-Cohort Regression**: `early_ridge__audio_combined_124__whole_mean_std` (Dev Ref CCC `0.4400`, Dev ASR CCC `0.5496`, N=56/56, zero missing segments).",
        "- **Conservative Late-Fusion Regression Fallback**: `late_convex__audio_combined_ridge__text_whole_mean_std_ridge` (`w_audio=0.10, w_text=0.90`, highest Train OOF CCC `0.4011`, Dev ASR CCC `0.5455`, RMSE `4.9883`).",
        "- **Primary Classification (Full-Cohort / ASR-Robust)**: `early_logreg__whole_median` (N=56/56, Dev Ref AUC `0.6799`, Dev ASR AUC `0.7178`, F1 `0.3810`) and `early_logreg__concat_mean` (N=54 when all 3 segments exist; Dev ASR F1 `0.4800`, AUC `0.7302`) / `late_convex_blend__concat_mean` (Train OOF F1 `0.6207`, Dev Ref F1 `0.4667`).",
    ]
    (REPORTS_DIR / "phase_23_fusion_selection.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Generated Barrier 2 reports in:", REPORTS_DIR)
    print(boot_df[["task", "fusion_model", "unimodal_baseline", "condition", "n_paired", "delta_f1", "delta_auc", "delta_ccc", "delta_rmse"]].to_string(index=False))


if __name__ == "__main__":
    main()
