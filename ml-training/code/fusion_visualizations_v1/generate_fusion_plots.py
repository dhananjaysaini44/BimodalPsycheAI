"""
Phase 21-23 Multimodal Fusion & Live Pipeline Visualization Suite.
Generates 10 publication-grade PNG figures (300 DPI) into:
    E:/Projects/BimodalPsycheAI/ml-training/visualizations/fusion/

Strict Guardrails:
- Train OOF / Dev Reference / Dev ASR splits ONLY.
- Official Test split (N=56, IDs 600-718) is strictly quarantined and never loaded.
- Zero participant IDs or raw transcript text are rendered in any figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

# Repository paths
REPO_ROOT = Path(r"E:\Projects\BimodalPsycheAI")
ML_ROOT = REPO_ROOT / "ml-training"
OUTPUTS_DIR = ML_ROOT / "outputs"
BENCHMARKS_DIR = ML_ROOT / "benchmarks"
FUSION_VIS_DIR = ML_ROOT / "visualizations" / "fusion"
FUSION_VIS_DIR.mkdir(parents=True, exist_ok=True)

RAW_AUDIO_DIR = OUTPUTS_DIR / "raw_audio_parity_v1" / "summaries"
ASR_DIR = OUTPUTS_DIR / "asr_eval_v1"
FUSION_DIR = OUTPUTS_DIR / "multimodal_fusion_v1"

# Match Phase 20 typography & color palette
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "semibold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.titlesize": 15,
    "figure.titleweight": "bold",
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

PRIMARY_COLOR = "#1f77b4"
SECONDARY_COLOR = "#ff7f0e"
SUCCESS_COLOR = "#2ca02c"
DANGER_COLOR = "#d62728"
PURPLE_COLOR = "#9467bd"
BROWN_COLOR = "#8c564b"
TEAL_COLOR = "#17becf"
SLATE_COLOR = "#475569"


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    """Save figure at 300 DPI with tight bounding box into visualizations/fusion/."""
    out_path = FUSION_VIS_DIR / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path.relative_to(ML_ROOT)}")
    return out_path


def _load_pred_csv(path: Path) -> pd.DataFrame:
    """Load Train OOF / Dev Ref / Dev ASR predictions, enforcing Test-split quarantine."""
    if "test" in path.name.lower():
        raise RuntimeError(f"Quarantine violation: refused to load test artifact {path.name}")
    df = pd.read_csv(path)
    if "Participant_ID" in df.columns:
        df = df.drop(columns=["Participant_ID"])
    return df


# ==============================================================================
# 1. Phase 21 Raw Audio Parity Comparison
# ==============================================================================

def plot_phase21_raw_audio_parity() -> None:
    comp = pd.read_csv(RAW_AUDIO_DIR / "phase9_vs_phase21_comparison.csv")
    cls_sum = pd.read_csv(RAW_AUDIO_DIR / "classification_summary.csv")
    reg_sum = pd.read_csv(RAW_AUDIO_DIR / "regression_summary.csv")

    cls_tau0 = cls_sum[cls_sum["threshold_mode"] == "default_tau0"].set_index("representation")
    reg_ridge = reg_sum[reg_sum["model"] == "ridge"].set_index("representation")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Left: Classification Dev F1 & ROC-AUC
    cls_items = [
        ("Phase 9\nMFCC (78-d)", "Phase 9 (Precomputed OpenSMILE 2.3.0)", "raw_mfcc", None),
        ("Phase 21\nMFCC (78-d)", "Phase 21 (Raw WAV Extracted)", "raw_mfcc_librosa", "raw_mfcc_librosa"),
        ("Phase 9\neGeMAPS (46-d)", "Phase 9 (Precomputed OpenSMILE 2.3.0)", "raw_egemaps", None),
        ("Phase 21\neGeMAPS (46-d)", "Phase 21 (Raw WAV Extracted)", "raw_egemaps_opensmile", "raw_egemaps_opensmile"),
        ("Phase 21\nCombined (124-d)", "Phase 21 (Raw WAV Extracted)", "raw_combined_mfcc_egemaps", "raw_combined_mfcc_egemaps"),
    ]
    labels, f1_vals, f1_err_lo, f1_err_hi = [], [], [], []
    auc_vals, auc_err_lo, auc_err_hi = [], [], []

    for lbl, src, rep, ci_key in cls_items:
        row = comp[(comp["task"] == "classification") & (comp["source"] == src) & (comp["representation"] == rep)].iloc[0]
        labels.append(lbl)
        f1 = float(row["dev_primary"])
        auc = float(row["dev_secondary"])
        f1_vals.append(f1)
        auc_vals.append(auc)
        if ci_key is not None and ci_key in cls_tau0.index:
            crow = cls_tau0.loc[ci_key]
            f1_err_lo.append(max(0.0, f1 - float(crow["dev_f1_ci95_low"])))
            f1_err_hi.append(max(0.0, float(crow["dev_f1_ci95_high"]) - f1))
            auc_err_lo.append(max(0.0, auc - float(crow["dev_roc_auc_ci95_low"])))
            auc_err_hi.append(max(0.0, float(crow["dev_roc_auc_ci95_high"]) - auc))
        else:
            f1_err_lo.append(0.0)
            f1_err_hi.append(0.0)
            auc_err_lo.append(0.0)
            auc_err_hi.append(0.0)

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(
        x - w / 2, f1_vals, width=w, color=PRIMARY_COLOR, edgecolor="black", linewidth=0.8,
        yerr=[f1_err_lo, f1_err_hi], capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#1e293b"},
        label="Dev F1 (95% CI where available)"
    )
    b2 = ax1.bar(
        x + w / 2, auc_vals, width=w, color=SECONDARY_COLOR, edgecolor="black", linewidth=0.8,
        yerr=[auc_err_lo, auc_err_hi], capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#1e293b"},
        label="Dev ROC-AUC (95% CI where available)"
    )
    ax1.axhline(0.5, color=DANGER_COLOR, linestyle=":", linewidth=1.1, label="Random ROC-AUC (0.50)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Development Score (N=56)")
    ax1.set_title("Classification Parity: LinearSVC (tau=0.0)")
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", fontsize=8.5)
    for bar, hi in zip(b1, f1_err_hi):
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, hi in zip(b2, auc_err_hi):
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Right: Regression Dev CCC & RMSE (twin axis)
    reg_items = [
        ("Phase 9\nMFCC (78-d)", "Phase 9 (Precomputed OpenSMILE 2.3.0)", "raw_mfcc", None),
        ("Phase 21\nMFCC (78-d)", "Phase 21 (Raw WAV Extracted)", "raw_mfcc_librosa", "raw_mfcc_librosa"),
        ("Phase 9\neGeMAPS (46-d)", "Phase 9 (Precomputed OpenSMILE 2.3.0)", "raw_egemaps", None),
        ("Phase 21\neGeMAPS (46-d)", "Phase 21 (Raw WAV Extracted)", "raw_egemaps_opensmile", "raw_egemaps_opensmile"),
        ("Phase 21\nCombined (124-d)", "Phase 21 (Raw WAV Extracted)", "raw_combined_mfcc_egemaps", "raw_combined_mfcc_egemaps"),
    ]
    r_labels, ccc_vals, ccc_lo, ccc_hi = [], [], [], []
    rmse_vals, rmse_lo, rmse_hi = [], [], []
    for lbl, src, rep, ci_key in reg_items:
        row = comp[(comp["task"] == "regression") & (comp["source"] == src) & (comp["representation"] == rep)].iloc[0]
        r_labels.append(lbl)
        ccc = float(row["dev_primary"])
        rmse = float(row["dev_secondary"])
        ccc_vals.append(ccc)
        rmse_vals.append(rmse)
        if ci_key is not None and ci_key in reg_ridge.index:
            rrow = reg_ridge.loc[ci_key]
            ccc_lo.append(max(0.0, ccc - float(rrow["dev_ccc_ci95_low"])))
            ccc_hi.append(max(0.0, float(rrow["dev_ccc_ci95_high"]) - ccc))
            rmse_lo.append(max(0.0, rmse - float(rrow["dev_rmse_ci95_low"])))
            rmse_hi.append(max(0.0, float(rrow["dev_rmse_ci95_high"]) - rmse))
        else:
            ccc_lo.append(0.0)
            ccc_hi.append(0.0)
            rmse_lo.append(0.0)
            rmse_hi.append(0.0)

    ax2_r = ax2.twinx()
    b3 = ax2.bar(
        x - w / 2, ccc_vals, width=w, color=SUCCESS_COLOR, edgecolor="black", linewidth=0.8,
        yerr=[ccc_lo, ccc_hi], capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#1e293b"},
        label="Dev Lin's CCC (left axis)"
    )
    b4 = ax2_r.bar(
        x + w / 2, rmse_vals, width=w, color=PURPLE_COLOR, alpha=0.85, edgecolor="black", linewidth=0.8,
        yerr=[rmse_lo, rmse_hi], capsize=4, error_kw={"elinewidth": 1.2, "ecolor": "#1e293b"},
        label="Dev RMSE (right axis)"
    )
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(r_labels, fontsize=9.5)
    ax2.set_ylim(-0.25, 0.55)
    ax2_r.set_ylim(0, 12.0)
    ax2.set_ylabel("Lin's Concordance Correlation (CCC)", color=SUCCESS_COLOR)
    ax2_r.set_ylabel("Root Mean Squared Error (RMSE)", color=PURPLE_COLOR)
    ax2.set_title("Regression Parity: Ridge Regression")
    ax2.grid(axis="y")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)

    for bar, hi in zip(b3, ccc_hi):
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, hi in zip(b4, rmse_hi):
        v = bar.get_height()
        ax2_r.text(bar.get_x() + bar.get_width() / 2, v + hi + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("Phase 21: Precomputed (Phase 9) vs. Live Raw WAV Audio Parity (Dev N=56)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "phase21_raw_audio_parity_comparison.png")


# ==============================================================================
# 2. Phase 22 ASR Benchmark & Drift
# ==============================================================================

def plot_phase22_asr_benchmark_and_drift() -> None:
    bench = pd.read_csv(ASR_DIR / "reports" / "sample_benchmark_summary.csv")
    drift = pd.read_csv(ASR_DIR / "drift" / "drift_comparison_table.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Left: Faster-Whisper WER, RTF, Peak RSS MB
    models = bench["model"].tolist()
    x = np.arange(len(models))
    w = 0.28

    ax1_r = ax1.twinx()
    b_wer = ax1.bar(x - w, bench["mean_wer"], width=w, color=PRIMARY_COLOR, edgecolor="black", linewidth=0.8, label="Mean WER (left)")
    b_med = ax1.bar(x, bench["median_wer"], width=w, color=TEAL_COLOR, edgecolor="black", linewidth=0.8, label="Median WER (left)")
    b_rtf = ax1.bar(x + w, bench["mean_rtf"], width=w, color=SECONDARY_COLOR, edgecolor="black", linewidth=0.8, label="Mean RTF (left)")
    ax1_r.plot(x, bench["peak_rss_mb"], color=DANGER_COLOR, marker="D", markersize=8, linewidth=2.2, label="Peak RSS RAM MB (right)")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{m}\n(Selected)" if m == "small.en" else m for m in models], fontweight="bold")
    ax1.set_ylim(0, 0.34)
    ax1_r.set_ylim(600, 1300)
    ax1.set_ylabel("Word Error Rate / Real-Time Factor")
    ax1_r.set_ylabel("Peak RSS Memory (MB)", color=DANGER_COLOR)
    ax1.set_title("Faster-Whisper CPU Benchmark (Sample Cohort)")
    ax1.grid(axis="y")

    for b in list(b_wer) + list(b_med) + list(b_rtf):
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for xi, ram in zip(x, bench["peak_rss_mb"]):
        ax1_r.text(xi, ram + 22, f"{ram:.0f} MB", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=DANGER_COLOR)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5)

    # Right: Reference vs ASR Drift for DistilBERT Regression CCC & Classification ROC-AUC
    drift_items = [
        ("Reg CCC\nWhole Mean+Std\n(N=56)", "regression", "whole__mean_std", "ccc"),
        ("Reg CCC\nMiddle Mean\n(N=56)", "regression", "middle__mean", "ccc"),
        ("Cls ROC-AUC\nWhole Median\n(N=56)", "classification", "whole__median", "roc_auc"),
        ("Cls ROC-AUC\nConcat Mean\n(N=54)", "classification", "concat__mean", "roc_auc"),
    ]
    d_labels, ref_vals, asr_vals = [], [], []
    for lbl, task, rep, metric in drift_items:
        r_ref = drift[(drift["task"] == task) & (drift["representation"] == rep) & (drift["source"] == "Reference")].iloc[0]
        r_asr = drift[(drift["task"] == task) & (drift["representation"] == rep) & (drift["source"] == "ASR")].iloc[0]
        d_labels.append(lbl)
        ref_vals.append(float(r_ref[metric]))
        asr_vals.append(float(r_asr[metric]))

    x2 = np.arange(len(d_labels))
    w2 = 0.35
    b_ref = ax2.bar(x2 - w2 / 2, ref_vals, width=w2, color=PRIMARY_COLOR, edgecolor="black", linewidth=0.8, label="Reference Transcripts")
    b_asr = ax2.bar(x2 + w2 / 2, asr_vals, width=w2, color=SUCCESS_COLOR, edgecolor="black", linewidth=0.8, label="Faster-Whisper small.en ASR")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(d_labels, fontsize=9)
    ax2.set_ylim(0, 0.85)
    ax2.set_ylabel("Development Metric Value")
    ax2.set_title("DistilBERT Reference vs. ASR Drift (CCC & ROC-AUC)")
    ax2.grid(axis="y")
    ax2.legend(loc="upper left", fontsize=9)

    for b in b_ref:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for b in b_asr:
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.suptitle("Phase 22: Faster-Whisper ASR Trade-Off & Downstream DistilBERT Drift")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "phase22_asr_benchmark_and_drift.png")


# ==============================================================================
# 3. Phase 23 Classification Fusion Comparison
# ==============================================================================

def _compute_unimodal_cls_metrics(name: str, condition: str) -> dict[str, float] | None:
    p = FUSION_DIR / "unimodal_frozen" / f"cls__{name}__{condition}.csv"
    if not p.exists():
        return None
    df = _load_pred_csv(p)
    y_true = df["y_true"].values
    # For audio_combined_124, margin is better on Dev Ref; for text, y_prob matches summary
    score_col = "y_prob" if "y_prob" in df.columns else "y_margin"
    y_score = df[score_col].values
    return {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def plot_phase23_classification_fusion_comparison() -> None:
    cls_df = pd.read_csv(FUSION_DIR / "classification" / "classification_fusion_metrics.csv")
    with open(FUSION_DIR / "unimodal_frozen" / "unimodal_freeze_summary.json", "r", encoding="utf-8") as f:
        uni = json.load(f)
    uni_cls = {item["name"]: item for item in uni["classification"]}

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    cohorts = [
        ("whole_median", "Whole Interview Median (N=56 Dev / N=163 Train)", "text_whole_median"),
        ("concat_mean", "3-Segment Concat Mean (N=54 Dev / N=157 Train)", "text_concat_mean"),
    ]
    metrics = [("f1", "F1-Score (Depressed)"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    cond_colors = {"train_oof": PRIMARY_COLOR, "dev_ref": SECONDARY_COLOR, "dev_asr": SUCCESS_COLOR}
    cond_labels = {"train_oof": "Train OOF", "dev_ref": "Dev Ref", "dev_asr": "Dev ASR"}

    for r_idx, (rep, rep_title, uni_text_key) in enumerate(cohorts):
        # Build ordered model list for this cohort
        model_specs = [
            ("Audio\n(124-d)", "uni_audio", "audio_combined_124"),
            ("Text\n(DistilBERT)", "uni_text", uni_text_key),
            ("Early\nLinearSVC", "fusion", f"early_linearsvc__{rep}"),
            ("Early\nLogReg", "fusion", f"early_logreg__{rep}"),
            ("Late\nConvex", "fusion", f"late_convex_blend__{rep}"),
            ("Late\nLogReg Meta", "fusion", f"late_logreg_meta__{rep}"),
            ("Bottleneck\nMLP (OOF)", "fusion", f"neural_bottleneck_mlp__{rep}"),
        ]

        for c_idx, (m_key, m_title) in enumerate(metrics):
            ax = axes[r_idx, c_idx]
            x = np.arange(len(model_specs))
            w = 0.26
            offsets = {"train_oof": -w, "dev_ref": 0.0, "dev_asr": w}

            for cond in ["train_oof", "dev_ref", "dev_asr"]:
                vals = []
                for _, kind, key in model_specs:
                    v = np.nan
                    if kind == "fusion":
                        sub = cls_df[(cls_df["model_id"] == key) & (cls_df["condition"] == cond)]
                        if not sub.empty:
                            v = float(sub.iloc[0][m_key])
                    elif kind == "uni_audio":
                        if cond in ("train_oof", "dev_ref"):
                            if m_key == "f1":
                                v = float(uni_cls[key]["oof_f1_prob"]) if cond == "train_oof" else float(uni_cls[key]["dev_ref"]["f1_cal_prob"])
                            elif m_key == "roc_auc":
                                v = float(uni_cls[key]["oof_roc_auc_prob"]) if cond == "train_oof" else float(uni_cls[key]["dev_ref"]["roc_auc_prob"])
                            else:
                                cm = _compute_unimodal_cls_metrics(key, cond)
                                v = cm["pr_auc"] if cm else np.nan
                    elif kind == "uni_text":
                        if m_key == "f1":
                            if cond == "train_oof":
                                v = float(uni_cls[key]["oof_f1_prob"])
                            else:
                                v = float(uni_cls[key][cond]["f1_cal_prob"])
                        elif m_key == "roc_auc":
                            if cond == "train_oof":
                                v = float(uni_cls[key]["oof_roc_auc_prob"])
                            else:
                                v = float(uni_cls[key][cond]["roc_auc_prob"])
                        else:
                            cm = _compute_unimodal_cls_metrics(key, cond)
                            v = cm["pr_auc"] if cm else np.nan
                    vals.append(v)

                plot_vals = [0.0 if np.isnan(val) else val for val in vals]
                bars = ax.bar(
                    x + offsets[cond], plot_vals, width=w,
                    color=cond_colors[cond], edgecolor="black", linewidth=0.7,
                    label=cond_labels[cond] if (r_idx == 0 and c_idx == 0) else None
                )
                for bar, raw_v in zip(bars, vals):
                    if np.isnan(raw_v):
                        bar.set_visible(False)
                    else:
                        ax.text(
                            bar.get_x() + bar.get_width() / 2, raw_v + 0.01,
                            f"{raw_v:.2f}", ha="center", va="bottom", fontsize=7, fontweight="bold", rotation=90
                        )

            ax.set_xticks(x)
            ax.set_xticklabels([m[0] for m in model_specs], fontsize=8.5)
            ax.set_ylim(0, 0.95)
            ax.set_ylabel(m_title)
            ax.set_title(f"{rep_title}\n{m_title}")
            ax.grid(axis="y")
            if m_key == "roc_auc":
                ax.axhline(0.5, color=DANGER_COLOR, linestyle=":", linewidth=1.0)

    axes[0, 0].legend(loc="upper left", ncol=3, fontsize=9)
    fig.suptitle("Phase 23: Multimodal Classification Fusion Comparison (Train OOF, Dev Ref, Dev ASR)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "phase23_classification_fusion_comparison.png")


# ==============================================================================
# 4. Phase 23 Classification ROC & PR Curves
# ==============================================================================

def plot_phase23_classification_roc_pr_curves() -> None:
    pred_dir = FUSION_DIR / "classification" / "predictions"
    uni_dir = FUSION_DIR / "unimodal_frozen"

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    specs = {
        "dev_ref": [
            ("Early LogReg (Whole Median, N=56)", pred_dir / "pred__early_logreg__whole_median__dev_ref.csv", "y_score", PRIMARY_COLOR, "-", 2.4),
            ("Early LogReg (Concat Mean, N=54)", pred_dir / "pred__early_logreg__concat_mean__dev_ref.csv", "y_score", SUCCESS_COLOR, "-", 2.4),
            ("Unimodal Text (Whole Median, N=56)", uni_dir / "cls__text_whole_median__dev_ref.csv", "y_prob", TEAL_COLOR, "--", 1.8),
            ("Unimodal Text (Concat Mean, N=54)", uni_dir / "cls__text_concat_mean__dev_ref.csv", "y_prob", PURPLE_COLOR, "--", 1.8),
            ("Unimodal Audio (Combined 124-d, N=56)", uni_dir / "cls__audio_combined_124__dev_ref.csv", "y_prob", SECONDARY_COLOR, ":", 1.8),
        ],
        "dev_asr": [
            ("Early LogReg (Whole Median, N=56)", pred_dir / "pred__early_logreg__whole_median__dev_asr.csv", "y_score", PRIMARY_COLOR, "-", 2.4),
            ("Early LogReg (Concat Mean, N=54)", pred_dir / "pred__early_logreg__concat_mean__dev_asr.csv", "y_score", SUCCESS_COLOR, "-", 2.4),
            ("Unimodal Text (Whole Median, N=56)", uni_dir / "cls__text_whole_median__dev_asr.csv", "y_prob", TEAL_COLOR, "--", 1.8),
            ("Unimodal Text (Concat Mean, N=54)", uni_dir / "cls__text_concat_mean__dev_asr.csv", "y_prob", PURPLE_COLOR, "--", 1.8),
        ],
    }

    row_titles = [("dev_ref", "Dev Reference Transcripts"), ("dev_asr", "Dev Faster-Whisper small.en ASR")]
    for r_idx, (cond, c_title) in enumerate(row_titles):
        ax_roc = axes[r_idx, 0]
        ax_pr = axes[r_idx, 1]

        prevalence = None
        for label, path, col, color, ls, lw in specs[cond]:
            df = _load_pred_csv(path)
            y_true = df["y_true"].values
            y_score = df[col].values
            if prevalence is None:
                prevalence = float(np.mean(y_true))

            fpr, tpr, _ = roc_curve(y_true, y_score)
            auc_val = roc_auc_score(y_true, y_score)
            ax_roc.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC={auc_val:.3f})")

            prec, rec, _ = precision_recall_curve(y_true, y_score)
            ap_val = average_precision_score(y_true, y_score)
            ax_pr.plot(rec, prec, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AP={ap_val:.3f})")

        ax_roc.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.1, label="Random (AUC=0.500)")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title(f"{c_title}: ROC Curves")
        ax_roc.grid(True)
        ax_roc.legend(loc="lower right", fontsize=8.5)

        if prevalence is not None:
            ax_pr.axhline(prevalence, color="#64748b", linestyle="--", linewidth=1.1, label=f"Baseline Prevalence ({prevalence:.3f})")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title(f"{c_title}: Precision-Recall Curves")
        ax_pr.set_xlim(0, 1.02)
        ax_pr.set_ylim(0, 1.02)
        ax_pr.grid(True)
        ax_pr.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Phase 23: Classification Discrimination Curves — Early Fusion vs. Unimodal Baselines")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "phase23_classification_roc_pr_curves.png")


# ==============================================================================
# 5. Phase 23 Classification Confusion Matrices
# ==============================================================================

def plot_phase23_classification_confusion_matrices() -> None:
    cls_df = pd.read_csv(FUSION_DIR / "classification" / "classification_fusion_metrics.csv")

    panels = [
        ("early_logreg__whole_median", "dev_ref", "Early LogReg (Whole Median) — Dev Ref (N=56)"),
        ("early_logreg__whole_median", "dev_asr", "Early LogReg (Whole Median) — Dev ASR (N=56)"),
        ("early_logreg__concat_mean", "dev_ref", "Early LogReg (Concat Mean) — Dev Ref (N=54)"),
        ("early_logreg__concat_mean", "dev_asr", "Early LogReg (Concat Mean) — Dev ASR (N=54)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (mid, cond, title) in zip(axes.flat, panels):
        row = cls_df[(cls_df["model_id"] == mid) & (cls_df["condition"] == cond)].iloc[0]
        tn, fp, fn, tp = int(row["tn"]), int(row["fp"]), int(row["fn"]), int(row["tp"])
        cm = np.array([[tn, fp], [fn, tp]])
        cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

        annot = np.array([
            [f"TN = {tn}\n({cm_pct[0,0]:.1f}%)", f"FP = {fp}\n({cm_pct[0,1]:.1f}%)"],
            [f"FN = {fn}\n({cm_pct[1,0]:.1f}%)", f"TP = {tp}\n({cm_pct[1,1]:.1f}%)"],
        ])

        sns.heatmap(
            cm, annot=annot, fmt="", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Pred Non-Dep (0)", "Pred Dep (1)"],
            yticklabels=["True Non-Dep (0)", "True Dep (1)"],
            linewidths=1.2, linecolor="#1e293b", annot_kws={"size": 11, "weight": "bold"}
        )
        ax.set_title(
            f"{title}\nF1={row['f1']:.4f} | AUC={row['roc_auc']:.4f} | BalAcc={row['balanced_accuracy']:.4f}",
            fontsize=11
        )

    fig.suptitle("Phase 23: Locked Classification Candidate Confusion Matrices (Dev Ref & Dev ASR)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "phase23_classification_confusion_matrices.png")


# ==============================================================================
# 6. Phase 23 Regression Fusion Comparison
# ==============================================================================

def plot_phase23_regression_fusion_comparison() -> None:
    reg_df = pd.read_csv(FUSION_DIR / "regression" / "regression_fusion_metrics.csv")
    with open(FUSION_DIR / "unimodal_frozen" / "unimodal_freeze_summary.json", "r", encoding="utf-8") as f:
        uni = json.load(f)
    uni_reg = {item["name"]: item for item in uni["regression"]}

    model_specs = [
        ("Audio Comb\nRidge (124-d)", "uni", "audio_combined_ridge"),
        ("Audio eGeMAPS\nXGB (46-d)", "uni", "audio_egemaps_xgboost"),
        ("Text Whole\nRidge (1536-d)", "uni", "text_whole_mean_std_ridge"),
        ("Text Middle\nRidge (768-d)", "uni", "text_middle_mean_ridge"),
        ("Early Ridge\n(Whole)", "fusion", "early_ridge__audio_combined_124__whole_mean_std"),
        ("Early SVR\n(Whole)", "fusion", "early_svr__audio_combined_124__whole_mean_std"),
        ("Early Ridge\n(Middle)", "fusion", "early_ridge__audio_combined_124__middle_mean"),
        ("Late Convex\n(Whole)", "fusion", "late_convex__audio_combined_ridge__text_whole_mean_std_ridge"),
        ("Late Ridge Meta\n(Whole)", "fusion", "late_ridge_meta__audio_combined_ridge__text_whole_mean_std_ridge"),
        ("CCC-MLP\n(OOF Best)", "mlp_oof", None),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    x = np.arange(len(model_specs))
    w = 0.26
    offsets = {"train_oof": -w, "dev_ref": 0.0, "dev_asr": w}
    cond_colors = {"train_oof": PRIMARY_COLOR, "dev_ref": SECONDARY_COLOR, "dev_asr": SUCCESS_COLOR}
    cond_labels = {"train_oof": "Train OOF (N=163)", "dev_ref": "Dev Ref (N=56)", "dev_asr": "Dev ASR (N=56)"}

    for ax, metric, ylabel, title, ylim in [
        (ax1, "ccc", "Lin's Concordance Correlation (CCC)", "Lin's CCC Across Fusion Architectures (Higher is Better)", (0, 0.68)),
        (ax2, "rmse", "Root Mean Squared Error (RMSE)", "PHQ-8 RMSE Across Fusion Architectures (Lower is Better)", (0, 11.2)),
    ]:
        for cond in ["train_oof", "dev_ref", "dev_asr"]:
            vals = []
            for _, kind, key in model_specs:
                v = np.nan
                if kind == "fusion":
                    sub = reg_df[(reg_df["model_id"] == key) & (reg_df["condition"] == cond)]
                    if not sub.empty:
                        v = float(sub.iloc[0][metric])
                elif kind == "uni":
                    if cond == "train_oof":
                        v = float(uni_reg[key][f"oof_{metric}"])
                    elif uni_reg[key][cond] is not None:
                        v = float(uni_reg[key][cond][metric])
                elif kind == "mlp_oof":
                    if cond == "train_oof" and metric == "ccc":
                        v = 0.2020  # Phase 23 CCC-MLP Train OOF (vs 0.1707)
                vals.append(v)

            plot_vals = [0.0 if np.isnan(val) else val for val in vals]
            bars = ax.bar(
                x + offsets[cond], plot_vals, width=w,
                color=cond_colors[cond], edgecolor="black", linewidth=0.7,
                label=cond_labels[cond] if ax is ax1 else None
            )
            for bar, raw_v in zip(bars, vals):
                if np.isnan(raw_v):
                    bar.set_visible(False)
                else:
                    fmt = f"{raw_v:.3f}" if metric == "ccc" else f"{raw_v:.2f}"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2, raw_v + (0.012 if metric == "ccc" else 0.18),
                        fmt, ha="center", va="bottom", fontsize=7.2, fontweight="bold", rotation=90
                    )

        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in model_specs], fontsize=8.5, rotation=20, ha="right")
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y")

    ax1.legend(loc="upper left", fontsize=9)
    ax2.text(
        0.98, 0.95, "Note: CCC-MLP Train OOF\n= 0.2020 / 0.1707\n(not selected for Dev)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor=SECONDARY_COLOR)
    )

    fig.suptitle("Phase 23: Multimodal Regression Fusion Comparison (Lin's CCC & RMSE)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "phase23_regression_fusion_comparison.png")


# ==============================================================================
# 7. Phase 23 Regression Actual vs Predicted
# ==============================================================================

def plot_phase23_regression_actual_vs_predicted() -> None:
    reg_df = pd.read_csv(FUSION_DIR / "regression" / "regression_fusion_metrics.csv")
    pred_dir = FUSION_DIR / "regression" / "predictions"

    panels = [
        ("early_ridge__audio_combined_124__whole_mean_std", "dev_ref", "Primary: Early Ridge (Whole Mean+Std) — Dev Ref"),
        ("early_ridge__audio_combined_124__whole_mean_std", "dev_asr", "Primary: Early Ridge (Whole Mean+Std) — Dev ASR"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "dev_ref", "Fallback: Late Convex Blend (0.10/0.90) — Dev Ref"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "dev_asr", "Fallback: Late Convex Blend (0.10/0.90) — Dev ASR"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    for ax, (mid, cond, title) in zip(axes.flat, panels):
        df = _load_pred_csv(pred_dir / f"pred__{mid}__{cond}.csv")
        row = reg_df[(reg_df["model_id"] == mid) & (reg_df["condition"] == cond)].iloc[0]

        y_true = df["y_true"].values
        y_pred = df["y_pred"].values
        in_bounds = (y_pred >= 0.0) & (y_pred <= 24.0)

        # Shaded [0, 24] clinical prediction band
        ax.axhspan(0, 24, color="#f0fdf4", alpha=0.55, zorder=0, label="[0, 24] Clinical PHQ-8 Range")
        ax.axhline(0, color="#15803d", linestyle=":", linewidth=1.0)
        ax.axhline(24, color="#15803d", linestyle=":", linewidth=1.0)
        ax.axhline(10, color=DANGER_COLOR, linestyle="--", linewidth=0.9, alpha=0.6)
        ax.axvline(10, color=DANGER_COLOR, linestyle="--", linewidth=0.9, alpha=0.6, label="PHQ-8 >= 10 Clinical Cutoff")

        ax.scatter(y_true[in_bounds], y_pred[in_bounds], color=PRIMARY_COLOR, edgecolor="black", alpha=0.82, s=52, zorder=3, label="In-Range Prediction")
        if (~in_bounds).any():
            ax.scatter(y_true[~in_bounds], y_pred[~in_bounds], color=DANGER_COLOR, marker="^", edgecolor="black", s=70, zorder=4, label=f"Unclipped Out-of-Range (n={(~in_bounds).sum()})")

        ax.plot([0, 24], [0, 24], color="black", linestyle="-", linewidth=1.4, label="Identity (y = x)")

        # Linear trend fit
        m, b = np.polyfit(y_true, y_pred, 1)
        xs = np.linspace(0, 24, 100)
        ax.plot(xs, m * xs + b, color=SECONDARY_COLOR, linestyle="-.", linewidth=1.6, label="Linear Fit")

        ax.set_xlim(-1, 25)
        ax.set_ylim(-5, 27)
        ax.set_xlabel("Actual PHQ-8 Score")
        ax.set_ylabel("Predicted PHQ-8 Score (Unclipped)")
        ax.set_title(title, fontsize=11.5)
        ax.grid(True)

        stats_txt = (
            f"CCC = {row['ccc']:.4f}\n"
            f"RMSE = {row['rmse']:.2f}\n"
            f"Spread Ratio = {row['spread_ratio']:.3f}"
        )
        ax.text(
            0.03, 0.96, stats_txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#94a3b8", alpha=0.92)
        )
        ax.legend(loc="lower right", fontsize=7.8)

    fig.suptitle("Phase 23: Actual vs. Predicted PHQ-8 Scores (Unclipped Raw Predictions, N=56)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "phase23_regression_actual_vs_predicted.png")


# ==============================================================================
# 8. Phase 23 Regression Residuals & Severity Diagnostics
# ==============================================================================

def plot_phase23_regression_residuals() -> None:
    pred_dir = FUSION_DIR / "regression" / "predictions"
    m_early = "early_ridge__audio_combined_124__whole_mean_std"
    m_late = "late_convex__audio_combined_ridge__text_whole_mean_std_ridge"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    bins = np.linspace(-16, 16, 17)

    for c_idx, (cond, c_label) in enumerate([("dev_ref", "Dev Reference (N=56)"), ("dev_asr", "Dev Faster-Whisper ASR (N=56)")]):
        df_e = _load_pred_csv(pred_dir / f"pred__{m_early}__{cond}.csv")
        df_l = _load_pred_csv(pred_dir / f"pred__{m_late}__{cond}.csv")

        res_e = df_e["y_true"].values - df_e["y_pred"].values
        res_l = df_l["y_true"].values - df_l["y_pred"].values

        # Top row: Residual histogram
        ax_hist = axes[0, c_idx]
        ax_hist.hist(res_e, bins=bins, alpha=0.55, color=PRIMARY_COLOR, edgecolor="black", label=f"Early Ridge (mean={res_e.mean():.2f}, sd={res_e.std():.2f})")
        ax_hist.hist(res_l, bins=bins, alpha=0.45, color=SECONDARY_COLOR, edgecolor="black", label=f"Late Convex (mean={res_l.mean():.2f}, sd={res_l.std():.2f})")
        ax_hist.axvline(0.0, color=DANGER_COLOR, linestyle="--", linewidth=1.4)
        ax_hist.set_xlabel("Residual (y_true - y_pred)")
        ax_hist.set_ylabel("Participant Count")
        ax_hist.set_title(f"{c_label}: Residual Distribution")
        ax_hist.grid(True)
        ax_hist.legend(loc="upper right", fontsize=8.5)

        # Bottom row: Absolute error by PHQ-8 clinical severity tier
        ax_sev = axes[1, c_idx]
        sev_bins = [-0.1, 4.5, 9.5, 14.5, 25.0]
        sev_labels = ["Minimal\n(0-4)", "Mild\n(5-9)", "Moderate\n(10-14)", "Mod-Severe+\n(15-24)"]
        tiers = pd.cut(df_e["y_true"], bins=sev_bins, labels=sev_labels)

        df_plot = pd.DataFrame({
            "Severity": np.concatenate([tiers.astype(str).values, tiers.astype(str).values]),
            "AbsError": np.concatenate([np.abs(res_e), np.abs(res_l)]),
            "Model": ["Early Ridge"] * len(res_e) + ["Late Convex"] * len(res_l),
        })

        sns.barplot(
            data=df_plot, x="Severity", y="AbsError", hue="Model", order=sev_labels,
            palette=[PRIMARY_COLOR, SECONDARY_COLOR], edgecolor="black", errorbar="se", ax=ax_sev
        )
        ax_sev.set_xlabel("True PHQ-8 Clinical Severity Tier")
        ax_sev.set_ylabel("Mean Absolute Error |y_true - y_pred|")
        ax_sev.set_title(f"{c_label}: Error by Clinical Severity")
        ax_sev.set_ylim(0, 14.5)
        ax_sev.grid(axis="y")
        ax_sev.legend(loc="upper left", fontsize=8.5)

    fig.suptitle("Phase 23: Regression Residual & Clinical Severity Error Diagnostics")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "phase23_regression_residuals.png")


# ==============================================================================
# 9. Phase 23 Paired Bootstrap Deltas Forest Plot
# ==============================================================================

def plot_phase23_paired_bootstrap_deltas() -> None:
    boot = pd.read_csv(FUSION_DIR / "reports" / "paired_bootstrap_differences.csv")
    cls_b = boot[boot["task"] == "classification"].copy()
    reg_b = boot[boot["task"] == "regression"].copy()

    def _short_name(s: str) -> str:
        return (
            s.replace("early_linearsvc__", "EarlySVC ")
            .replace("early_logreg__", "EarlyLogReg ")
            .replace("late_logreg_meta__", "LateMeta ")
            .replace("late_convex_blend__", "LateConvex ")
            .replace("early_ridge__audio_combined_124__", "EarlyRidge ")
            .replace("late_convex__audio_combined_ridge__", "LateConvex ")
            .replace("text_whole_mean_std_ridge", "TextWhole")
            .replace("text_middle_mean_ridge", "TextMid")
            .replace("audio_combined_ridge", "AudioComb")
            .replace("text_whole_median", "TextWhole")
            .replace("text_concat_mean", "TextConcat")
            .replace("audio_combined_124", "Audio124")
            .replace("whole_median", "WholeMed")
            .replace("concat_mean", "ConcatMean")
            .replace("whole_mean_std", "WholeMeanStd")
        )

    cls_b["label"] = cls_b.apply(
        lambda r: f"{_short_name(r['fusion_model'])} vs {_short_name(r['unimodal_baseline'])} ({r['condition']})", axis=1
    )
    reg_b["label"] = reg_b.apply(
        lambda r: f"{_short_name(r['fusion_model'])} vs {_short_name(r['unimodal_baseline'])} ({r['condition']})", axis=1
    )

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    forest_specs = [
        (axes[0, 0], cls_b, "delta_f1", "delta_f1_ci_low", "delta_f1_ci_high", "Classification: Delta F1 (Fusion - Unimodal)", True),
        (axes[0, 1], cls_b, "delta_auc", "delta_auc_ci_low", "delta_auc_ci_high", "Classification: Delta ROC-AUC (Fusion - Unimodal)", True),
        (axes[1, 0], reg_b, "delta_ccc", "delta_ccc_ci_low", "delta_ccc_ci_high", "Regression: Delta Lin's CCC (Fusion - Unimodal)", True),
        (axes[1, 1], reg_b, "delta_rmse", "delta_rmse_ci_low", "delta_rmse_ci_high", "Regression: Delta RMSE (Negative = Improvement)", False),
    ]

    for ax, df_sub, col, lo_col, hi_col, title, higher_better in forest_specs:
        y = np.arange(len(df_sub))
        vals = df_sub[col].values
        err_lo = vals - df_sub[lo_col].values
        err_hi = df_sub[hi_col].values - vals

        colors = [
            SUCCESS_COLOR if ((v > 0 and higher_better) or (v < 0 and not higher_better)) else DANGER_COLOR
            for v in vals
        ]

        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
        for yi, v, elo, ehi, col_c in zip(y, vals, err_lo, err_hi, colors):
            ax.errorbar(
                v, yi, xerr=[[max(0.0, elo)], [max(0.0, ehi)]],
                fmt="o", color=col_c, ecolor=col_c, elinewidth=1.8, capsize=4, markersize=6.5
            )
            ax.text(v, yi + 0.18, f"{v:+.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

        ax.set_yticks(y)
        ax.set_yticklabels(df_sub["label"].values, fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlabel("Paired Bootstrap Difference (95% CI, B=1,000)")
        ax.set_title(title, fontsize=11.5)
        ax.grid(axis="x")

    fig.suptitle("Phase 23: Paired Bootstrap Differences — Multimodal Fusion vs. Unimodal Baselines")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "phase23_paired_bootstrap_deltas.png")


# ==============================================================================
# 10. End-to-End Modality Progression (Phase 9 -> Phase 23)
# ==============================================================================

def plot_end_to_end_modality_progression() -> None:
    cls_bench = pd.read_csv(BENCHMARKS_DIR / "classification_benchmark.csv")
    reg_bench = pd.read_csv(BENCHMARKS_DIR / "regression_benchmark.csv")
    p21_comp = pd.read_csv(RAW_AUDIO_DIR / "phase9_vs_phase21_comparison.csv")
    asr_drift = pd.read_csv(ASR_DIR / "drift" / "drift_comparison_table.csv")
    cls_fus = pd.read_csv(FUSION_DIR / "classification" / "classification_fusion_metrics.csv")
    reg_fus = pd.read_csv(FUSION_DIR / "regression" / "regression_fusion_metrics.csv")

    # Pull verified values directly from CSVs
    # Classification milestones
    c_p9 = cls_bench[cls_bench["Feature_Representation"].str.contains("raw_mfcc")].iloc[0]
    c_p13 = cls_bench[cls_bench["Feature_Representation"].str.contains("vgg16 \\(mean,")].iloc[0]
    c_p17a = cls_bench[cls_bench["Feature_Representation"].str.contains("char_tfidf")].iloc[0]
    c_p17b = cls_bench[cls_bench["Feature_Representation"].str.contains("middle segment mean")].iloc[0]
    c_p18b = cls_bench[cls_bench["Feature_Representation"].str.contains("whole__median")].iloc[0]
    c_p21 = p21_comp[(p21_comp["task"] == "classification") & (p21_comp["representation"] == "raw_combined_mfcc_egemaps")].iloc[0]
    c_p22 = asr_drift[(asr_drift["task"] == "classification") & (asr_drift["representation"] == "whole__median") & (asr_drift["source"] == "ASR")].iloc[0]
    c_p23_ref = cls_fus[(cls_fus["model_id"] == "early_logreg__whole_median") & (cls_fus["condition"] == "dev_ref")].iloc[0]
    c_p23_asr = cls_fus[(cls_fus["model_id"] == "early_logreg__whole_median") & (cls_fus["condition"] == "dev_asr")].iloc[0]
    c_p23_con = cls_fus[(cls_fus["model_id"] == "early_logreg__concat_mean") & (cls_fus["condition"] == "dev_asr")].iloc[0]

    c_stages = [
        "Ph 9: Classical\nAudio (MFCC)",
        "Ph 13A: Deep\nAudio (VGG16)",
        "Ph 17A: Text\nChar TF-IDF",
        "Ph 17B.1: MiniLM\nMiddle Mean",
        "Ph 18B: DistilBERT\nWhole Median",
        "Ph 21: Live Raw\nAudio (124-d)",
        "Ph 22: DistilBERT\nASR (small.en)",
        "Ph 23: Fusion\nWhole (Dev Ref)",
        "Ph 23: Fusion\nWhole (Dev ASR)",
        "Ph 23: Fusion\nConcat (Dev ASR)",
    ]
    c_f1 = [
        float(c_p9["Primary_Metric_Value"]),
        float(c_p13["Primary_Metric_Value"]),
        float(c_p17a["Primary_Metric_Value"]),
        float(c_p17b["Primary_Metric_Value"]),
        float(c_p18b["Primary_Metric_Value"]),
        float(c_p21["dev_primary"]),
        float(c_p22["f1"]),
        float(c_p23_ref["f1"]),
        float(c_p23_asr["f1"]),
        float(c_p23_con["f1"]),
    ]
    c_auc = [
        float(c_p9["Secondary_Metric_2_Value"]),
        float(c_p13["Secondary_Metric_2_Value"]),
        float(c_p17a["Secondary_Metric_2_Value"]),
        float(c_p17b["Secondary_Metric_2_Value"]),
        float(c_p18b["Secondary_Metric_2_Value"]),
        float(c_p21["dev_secondary"]),
        float(c_p22["roc_auc"]),
        float(c_p23_ref["roc_auc"]),
        float(c_p23_asr["roc_auc"]),
        float(c_p23_con["roc_auc"]),
    ]

    # Regression milestones
    r_p9 = reg_bench[reg_bench["Feature_Representation"].str.contains("raw_mfcc")].iloc[0]
    r_p13 = reg_bench[(reg_bench["Modality"] == "Voice/Audio") & (reg_bench["Model"] == "MLP Regressor")].iloc[0]
    r_p17a = reg_bench[reg_bench["Feature_Representation"].str.contains("char_tfidf")].iloc[0]
    r_p17b = reg_bench[reg_bench["Feature_Representation"].str.contains("whole__median")].iloc[0]
    r_p18b = reg_bench[reg_bench["Feature_Representation"].str.contains("whole__mean_std")].iloc[0]
    r_p21 = p21_comp[(p21_comp["task"] == "regression") & (p21_comp["representation"] == "raw_combined_mfcc_egemaps")].iloc[0]
    r_p22 = asr_drift[(asr_drift["task"] == "regression") & (asr_drift["representation"] == "whole__mean_std") & (asr_drift["source"] == "ASR")].iloc[0]
    r_p23_ref = reg_fus[(reg_fus["model_id"] == "early_ridge__audio_combined_124__whole_mean_std") & (reg_fus["condition"] == "dev_ref")].iloc[0]
    r_p23_asr = reg_fus[(reg_fus["model_id"] == "early_ridge__audio_combined_124__whole_mean_std") & (reg_fus["condition"] == "dev_asr")].iloc[0]

    r_stages = [
        "Ph 9: Classical\nAudio (MFCC)",
        "Ph 13A: Deep\nAudio (DenseNet)",
        "Ph 17A: Text\nChar TF-IDF",
        "Ph 17B.1: MiniLM\nWhole Median",
        "Ph 18B: DistilBERT\nWhole Mean+Std",
        "Ph 21: Live Raw\nAudio (124-d)",
        "Ph 22: DistilBERT\nASR (small.en)",
        "Ph 23: Early Ridge\nFusion (Dev Ref)",
        "Ph 23: Early Ridge\nFusion (Dev ASR)",
    ]
    r_ccc = [
        float(r_p9["Primary_Metric_Value"]),
        float(r_p13["Primary_Metric_Value"]),
        float(r_p17a["Primary_Metric_Value"]),
        float(r_p17b["Primary_Metric_Value"]),
        float(r_p18b["Primary_Metric_Value"]),
        float(r_p21["dev_primary"]),
        float(r_p22["ccc"]),
        float(r_p23_ref["ccc"]),
        float(r_p23_asr["ccc"]),
    ]
    r_rmse = [
        float(r_p9["Secondary_Metric_1_Value"]),
        float(r_p13["Secondary_Metric_1_Value"]),
        float(r_p17a["Secondary_Metric_1_Value"]),
        float(r_p17b["Secondary_Metric_1_Value"]),
        float(r_p18b["Secondary_Metric_1_Value"]),
        float(r_p21["dev_secondary"]),
        float(r_p22["rmse"]),
        float(r_p23_ref["rmse"]),
        float(r_p23_asr["rmse"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6.5))

    x1 = np.arange(len(c_stages))
    ax1.plot(x1, c_auc, marker="o", markersize=7.5, linewidth=2.3, color=PRIMARY_COLOR, label="Dev ROC-AUC")
    ax1.plot(x1, c_f1, marker="s", markersize=7.0, linewidth=2.3, color=SECONDARY_COLOR, label="Dev F1-Score")
    ax1.axvspan(6.5, 9.5, color="#f0fdf4", alpha=0.65, zorder=0, label="Phase 23 Final Fusion")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(c_stages, rotation=32, ha="right", fontsize=8.5)
    ax1.set_ylim(0.15, 0.85)
    ax1.set_ylabel("Development Metric")
    ax1.set_title("Classification Trajectory (Phase 9 -> Phase 23)")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=9)
    for xi, (f1v, aucv) in enumerate(zip(c_f1, c_auc)):
        ax1.text(xi, aucv + 0.015, f"{aucv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PRIMARY_COLOR)
        ax1.text(xi, f1v - 0.032, f"{f1v:.3f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color=SECONDARY_COLOR)

    x2 = np.arange(len(r_stages))
    ax2_r = ax2.twinx()
    l1 = ax2.plot(x2, r_ccc, marker="o", markersize=7.5, linewidth=2.3, color=SUCCESS_COLOR, label="Dev Lin's CCC (left)")
    l2 = ax2_r.plot(x2, r_rmse, marker="^", markersize=7.5, linewidth=2.0, linestyle="--", color=PURPLE_COLOR, label="Dev RMSE (right)")
    ax2.axvspan(6.5, 8.5, color="#f0fdf4", alpha=0.65, zorder=0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_stages, rotation=32, ha="right", fontsize=8.5)
    ax2.set_ylim(0.05, 0.65)
    ax2_r.set_ylim(4.0, 9.5)
    ax2.set_ylabel("Lin's Concordance Correlation (CCC)", color=SUCCESS_COLOR)
    ax2_r.set_ylabel("PHQ-8 RMSE", color=PURPLE_COLOR)
    ax2.set_title("Regression Trajectory (Phase 9 -> Phase 23)")
    ax2.grid(True)

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", fontsize=9)
    for xi, (cccv, rmsev) in enumerate(zip(r_ccc, r_rmse)):
        ax2.text(xi, cccv + 0.015, f"{cccv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=SUCCESS_COLOR)
        ax2_r.text(xi, rmsev + 0.14, f"{rmsev:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PURPLE_COLOR)

    fig.suptitle("End-to-End Modality Progression: Classical Audio -> Deep Audio -> Transformer Text -> Live ASR & Fusion")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, "end_to_end_modality_progression.png")


def generate_all() -> list[Path]:
    """Generate all 10 Phase 21-23 fusion visualizations."""
    generators = [
        plot_phase21_raw_audio_parity,
        plot_phase22_asr_benchmark_and_drift,
        plot_phase23_classification_fusion_comparison,
        plot_phase23_classification_roc_pr_curves,
        plot_phase23_classification_confusion_matrices,
        plot_phase23_regression_fusion_comparison,
        plot_phase23_regression_actual_vs_predicted,
        plot_phase23_regression_residuals,
        plot_phase23_paired_bootstrap_deltas,
        plot_end_to_end_modality_progression,
    ]
    outputs = []
    for fn in generators:
        fn()
    return sorted(FUSION_VIS_DIR.glob("*.png"))


if __name__ == "__main__":
    generated = generate_all()
    print(f"\nTotal PNGs in {FUSION_VIS_DIR}: {len(generated)}")
    for p in generated:
        print(f" - {p.name}")
