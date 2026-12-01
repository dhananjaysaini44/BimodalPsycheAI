"""
Phase 24 Stage 3: Generate Publication-Grade Deployed Model Visuals (300 DPI).

Saves 7 PNGs strictly from Official Test (N=56 / N=45-46) and Dev comparison
summary/prediction CSVs into ml-training/visualizations/deployed/.
Zero participant IDs, individual PHQ-8 scores, or transcript text are annotated.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve, roc_curve

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import OUTPUTS_DIR

ROOT = CODE_DIR.parent
OUT_TEST = OUTPUTS_DIR / "multimodal_final_test_v1"
REPORTS_DIR = OUT_TEST / "reports"
PRED_DIR = OUT_TEST / "predictions"
FUSION_REPORTS = OUTPUTS_DIR / "multimodal_fusion_v1"
DEPLOYED_VIZ_DIR = ROOT / "visualizations" / "deployed"
DEPLOYED_VIZ_DIR.mkdir(parents=True, exist_ok=True)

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
    "legend.fontsize": 10,
    "figure.titlesize": 15,
    "figure.titleweight": "bold",
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
})

PRIMARY = "#1f77b4"
SECONDARY = "#ff7f0e"
SUCCESS = "#2ca02c"
DANGER = "#d62728"
PURPLE = "#9467bd"
TEAL = "#17becf"
GRAY = "#7f7f7f"


def plot_1_cls_test_comparison(df_cls: pd.DataFrame) -> None:
    models = [
        ("unimodal_audio_combined_124", "Audio\n(124-d SVC)"),
        ("unimodal_text_whole_median", "Text\n(Whole Med)"),
        ("unimodal_text_concat_mean", "Text\n(Concat Mean)"),
        ("early_logreg__whole_median", "Early LogReg\n(Whole Med)*"),
        ("early_logreg__concat_mean", "Early LogReg\n(Concat Mean)*"),
        ("late_convex_blend__concat_mean", "Late Convex\n(Concat Mean)"),
        ("late_logreg_meta__whole_median", "Late Meta\n(Whole Med)"),
    ]
    metrics = [("f1", "F1 Score"), ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), dpi=300)
    x = np.arange(len(models))
    w = 0.36

    for ax, (col, title) in zip(axes, metrics):
        ref_vals, asr_vals = [], []
        for mid, _ in models:
            if mid == "unimodal_audio_combined_124":
                v = float(df_cls[(df_cls["model_id"] == mid) & (df_cls["condition"] == "test_audio")][col].iloc[0])
                ref_vals.append(v)
                asr_vals.append(v)
            else:
                ref_vals.append(float(df_cls[(df_cls["model_id"] == mid) & (df_cls["condition"] == "test_ref")][col].iloc[0]))
                asr_vals.append(float(df_cls[(df_cls["model_id"] == mid) & (df_cls["condition"] == "test_asr")][col].iloc[0]))
        b1 = ax.bar(x - w / 2, ref_vals, w, label="Test Reference", color=PRIMARY, edgecolor="black", linewidth=0.7)
        b2 = ax.bar(x + w / 2, asr_vals, w, label="Test ASR (small.en)", color=SECONDARY, edgecolor="black", linewidth=0.7)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in models], rotation=22, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        ax.grid(axis="y")
        if col == "f1":
            ax.legend(loc="upper left", frameon=True)

    fig.suptitle("Phase 24 Official Test Classification: Multimodal Fusion vs. Unimodal Baselines (*Deployed)", y=1.03)
    fig.tight_layout()
    fig.savefig(DEPLOYED_VIZ_DIR / "deployed_classification_test_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_2_cls_roc_pr_curves() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.5), dpi=300)
    curves = [
        ("early_logreg__whole_median", "Early LogReg (Whole Med, N=56)", PRIMARY, "-"),
        ("early_logreg__concat_mean", "Early LogReg (Concat Mean, N=45/46)", SUCCESS, "-"),
        ("unimodal_text_whole_median", "Unimodal Text (Whole Med)", PURPLE, "--"),
        ("unimodal_audio_combined_124", "Unimodal Audio (124-d)", GRAY, ":"),
    ]
    for col_idx, (cond, cond_title) in enumerate([("test_ref", "Official Test Reference"), ("test_asr", "Official Test ASR (small.en)")]):
        ax_roc = axes[0, col_idx]
        ax_pr = axes[1, col_idx]
        for mid, label, color, ls in curves:
            c_use = "test_audio" if mid == "unimodal_audio_combined_124" else cond
            df = pd.read_csv(PRED_DIR / f"cls__{mid}__{c_use}.csv")
            y = df["y_true"].to_numpy(dtype=int)
            s = df["y_score"].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y, s)
            roc_a = auc(fpr, tpr)
            prec, rec, _ = precision_recall_curve(y, s)
            pr_a = auc(rec, prec)
            ax_roc.plot(fpr, tpr, linestyle=ls, linewidth=2.1, color=color, label=f"{label} (AUC={roc_a:.3f})")
            ax_pr.plot(rec, prec, linestyle=ls, linewidth=2.1, color=color, label=f"{label} (PR-AUC={pr_a:.3f})")

        ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
        ax_roc.set_title(f"ROC Curve — {cond_title}")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.grid(True)
        ax_roc.legend(loc="lower right", fontsize=8.5)

        ax_pr.set_title(f"Precision-Recall Curve — {cond_title}")
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_xlim(0, 1.02)
        ax_pr.set_ylim(0, 1.05)
        ax_pr.grid(True)
        ax_pr.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Phase 24 Deployed Classification: ROC & PR Curves on Official Test (Ref vs. ASR)", y=1.01)
    fig.tight_layout()
    fig.savefig(DEPLOYED_VIZ_DIR / "deployed_classification_roc_pr_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_3_cls_confusion_matrices(df_cls: pd.DataFrame) -> None:
    panels = [
        ("early_logreg__whole_median", "test_ref", "Early LogReg (Whole Med)\nTest Reference (N=56)"),
        ("early_logreg__whole_median", "test_asr", "Early LogReg (Whole Med)\nTest ASR (N=56)"),
        ("early_logreg__concat_mean", "test_ref", "Early LogReg (Concat Mean)\nTest Reference (N=45)"),
        ("early_logreg__concat_mean", "test_asr", "Early LogReg (Concat Mean)\nTest ASR (N=46)"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), dpi=300)
    for ax, (mid, cond, title) in zip(axes, panels):
        row = df_cls[(df_cls["model_id"] == mid) & (df_cls["condition"] == cond)].iloc[0]
        cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["True 0", "True 1"],
                    annot_kws={"size": 12, "weight": "bold"})
        ax.set_title(f"{title}\nF1={row['f1']:.3f}, AUC={row['roc_auc']:.3f}", fontsize=10.5)
    fig.suptitle("Phase 24 Deployed Classification Confusion Matrices (Official Test)", y=1.06)
    fig.tight_layout()
    fig.savefig(DEPLOYED_VIZ_DIR / "deployed_classification_confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_4_reg_test_comparison(df_reg: pd.DataFrame) -> None:
    models = [
        ("unimodal_audio_combined_ridge", "Audio Ridge\n(124-d)"),
        ("unimodal_text_whole_mean_std_ridge", "Text Ridge\n(Whole Mean+Std)"),
        ("early_ridge__audio_combined_124__whole_mean_std", "Early Ridge*\n(Primary)"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "Late Convex*\n(Fallback)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    x = np.arange(len(models))
    w = 0.35

    for ax, (col, title, ylim) in zip(axes, [("ccc", "Lin's CCC (Higher Better)", (0, 0.65)), ("rmse", "Unclipped RMSE (Lower Better)", (0, 9.0))]):
        ref_v, asr_v = [], []
        for mid, _ in models:
            if mid == "unimodal_audio_combined_ridge":
                v = float(df_reg[(df_reg["model_id"] == mid) & (df_reg["condition"] == "test_audio")][col].iloc[0])
                ref_v.append(v)
                asr_v.append(v)
            else:
                ref_v.append(float(df_reg[(df_reg["model_id"] == mid) & (df_reg["condition"] == "test_ref")][col].iloc[0]))
                asr_v.append(float(df_reg[(df_reg["model_id"] == mid) & (df_reg["condition"] == "test_asr")][col].iloc[0]))
        b1 = ax.bar(x - w / 2, ref_v, w, label="Test Reference", color=PRIMARY, edgecolor="black", linewidth=0.7)
        b2 = ax.bar(x + w / 2, asr_v, w, label="Test ASR (small.en)", color=SECONDARY, edgecolor="black", linewidth=0.7)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015 * ylim[1], f"{h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in models], fontsize=9.5)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(axis="y")
        ax.legend(loc="best", frameon=True)

    fig.suptitle("Phase 24 Official Test Regression: Multimodal Fusion vs. Unimodal Baselines (N=56)", y=1.03)
    fig.tight_layout()
    fig.savefig(DEPLOYED_VIZ_DIR / "deployed_regression_test_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_5_reg_actual_vs_pred(df_reg: pd.DataFrame) -> None:
    panels = [
        ("early_ridge__audio_combined_124__whole_mean_std", "test_ref", "Primary Early Ridge — Test Ref (N=56)"),
        ("early_ridge__audio_combined_124__whole_mean_std", "test_asr", "Primary Early Ridge — Test ASR (N=56)"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "test_ref", "Fallback Late Convex — Test Ref (N=56)"),
        ("late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "test_asr", "Fallback Late Convex — Test ASR (N=56)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5), dpi=300)
    for ax, (mid, cond, title) in zip(axes.flat, panels):
        df = pd.read_csv(PRED_DIR / f"reg__{mid}__{cond}.csv")
        row = df_reg[(df_reg["model_id"] == mid) & (df_reg["condition"] == cond)].iloc[0]
        yt = df["y_true"].to_numpy(dtype=float)
        yp = df["y_pred"].to_numpy(dtype=float)
        color = PRIMARY if cond == "test_ref" else SECONDARY
        ax.axhspan(0, 24, color="#eef2ff", alpha=0.35, label="Clinical [0, 24] Range")
        ax.scatter(yt, yp, color=color, alpha=0.8, edgecolor="black", linewidth=0.5, s=48)
        ax.plot([0, 24], [0, 24], "k--", linewidth=1.4, label="Identity (y = x)")
        ax.axvline(10, color=DANGER, linestyle=":", linewidth=1.1, alpha=0.7, label="PHQ-8 >= 10 Cutoff")
        ax.set_xlim(-1, 25)
        ax.set_ylim(-5, 29)
        ax.set_xlabel("Actual PHQ_Score")
        ax.set_ylabel("Predicted PHQ_Score (Unclipped)")
        ax.set_title(f"{title}\nCCC={row['ccc']:.3f}, RMSE={row['rmse']:.3f}, Spread={row['spread_ratio']:.3f}")
        ax.grid(True)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle("Phase 24 Deployed Regression: Actual vs. Predicted PHQ_Score (Official Test, Unclipped)", y=1.01)
    fig.tight_layout()
    fig.savefig(DEPLOYED_VIZ_DIR / "deployed_regression_actual_vs_predicted.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_6_reg_residuals() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=300)
    for cond, label, color in [("test_ref", "Test Reference", PRIMARY), ("test_asr", "Test ASR (small.en)", SECONDARY)]:
        df = pd.read_csv(PRED_DIR / f"reg__early_ridge__audio_combined_124__whole_mean_std__{cond}.csv")
        res = df["residual"].to_numpy(dtype=float)
        yt = df["y_true"].to_numpy(dtype=float)
        sns.kdeplot(res, ax=axes[0], color=color, linewidth=2.2, fill=True, alpha=0.22, label=f"{label} (SD={np.std(res, ddof=1):.2f})")
        axes[1].scatter(yt, res, color=color, alpha=0.75, edgecolor="black", linewidth=0.5, s=45, label=label)

    axes[0].axvline(0, color="black", linestyle="--", linewidth=1.2)
    axes[0].set_title("Residual Distribution (y_true - y_pred) — Primary Early Ridge")
    axes[0].set_xlabel("Residual (PHQ-8 Points)")
    axes[0].set_ylabel("Density")
    axes[0].grid(True)
    axes[0].legend()

    axes[1].axhline(0, color="black", linestyle="--", linewidth=1.2)
    axes[1].axvline(10, color=DANGER, linestyle=":", linewidth=1.1, label="PHQ-8 >= 10 Cutoff")
    axes[1].set_title("Residuals vs. Actual Severity — Primary Early Ridge")
    axes[1].set_xlabel("Actual PHQ_Score")
    axes[1].set_ylabel("Residual (y_true - y_pred)")
    axes[1].grid(True)
    axes[1].legend()

    fig.suptitle("Phase 24 Deployed Regression Residual Diagnostics (Official Test, N=56)", y=1.03)
    fig.tight_layout()
    fig.savefig(DEPLOYED_VIZ_DIR / "deployed_regression_residuals.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_7_dev_vs_test_and_bootstrap(df_cls_test: pd.DataFrame, df_reg_test: pd.DataFrame) -> None:
    df_cls_dev = pd.read_csv(FUSION_REPORTS / "classification" / "classification_fusion_metrics.csv")
    df_reg_dev = pd.read_csv(FUSION_REPORTS / "regression" / "regression_fusion_metrics.csv")
    df_boot = pd.read_csv(REPORTS_DIR / "paired_bootstrap_test_deltas.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=300)

    # Left: Dev vs Test Generalization (4 bars per group: Dev Ref, Test Ref, Dev ASR, Test ASR)
    items = [
        ("Early LogReg\nWhole Med (F1)", "cls", "early_logreg__whole_median", "f1"),
        ("Early LogReg\nWhole Med (AUC)", "cls", "early_logreg__whole_median", "roc_auc"),
        ("Early LogReg\nConcat (F1)", "cls", "early_logreg__concat_mean", "f1"),
        ("Early Ridge\nWhole M+S (CCC)", "reg", "early_ridge__audio_combined_124__whole_mean_std", "ccc"),
    ]
    x = np.arange(len(items))
    w = 0.2
    vals = {c: [] for c in ("dev_ref", "test_ref", "dev_asr", "test_asr")}
    for _, kind, mid, col in items:
        d_dev = df_cls_dev if kind == "cls" else df_reg_dev
        d_tst = df_cls_test if kind == "cls" else df_reg_test
        vals["dev_ref"].append(float(d_dev[(d_dev["model_id"] == mid) & (d_dev["condition"] == "dev_ref")][col].iloc[0]))
        vals["dev_asr"].append(float(d_dev[(d_dev["model_id"] == mid) & (d_dev["condition"] == "dev_asr")][col].iloc[0]))
        vals["test_ref"].append(float(d_tst[(d_tst["model_id"] == mid) & (d_tst["condition"] == "test_ref")][col].iloc[0]))
        vals["test_asr"].append(float(d_tst[(d_tst["model_id"] == mid) & (d_tst["condition"] == "test_asr")][col].iloc[0]))

    for offset, key, lbl, colr in [
        (-1.5 * w, "dev_ref", "Dev Ref (P23)", "#aec7e8"),
        (-0.5 * w, "test_ref", "Test Ref (P24)", PRIMARY),
        (0.5 * w, "dev_asr", "Dev ASR (P23)", "#ffbb78"),
        (1.5 * w, "test_asr", "Test ASR (P24)", SECONDARY),
    ]:
        bars = axes[0].bar(x + offset, vals[key], w, label=lbl, color=colr, edgecolor="black", linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([it[0] for it in items], fontsize=9)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("Dev (Phase 23) vs. Official Test (Phase 24) Generalization")
    axes[0].grid(axis="y")
    axes[0].legend(loc="upper right", fontsize=8.5)

    # Right: Paired Bootstrap Deltas on Official Test
    boot_sel = [
        ("classification", "early_logreg__whole_median", "unimodal_text_whole_median", "test_ref", "delta_f1", "Cls WholeMed vs Text (Ref) dF1"),
        ("classification", "early_logreg__whole_median", "unimodal_text_whole_median", "test_asr", "delta_f1", "Cls WholeMed vs Text (ASR) dF1"),
        ("classification", "early_logreg__concat_mean", "unimodal_text_concat_mean", "test_ref", "delta_f1", "Cls Concat vs Text (Ref) dF1"),
        ("classification", "early_logreg__concat_mean", "unimodal_text_concat_mean", "test_asr", "delta_f1", "Cls Concat vs Text (ASR) dF1"),
        ("regression", "early_ridge__audio_combined_124__whole_mean_std", "unimodal_text_whole_mean_std_ridge", "test_ref", "delta_ccc", "Reg EarlyRidge vs Text (Ref) dCCC"),
        ("regression", "early_ridge__audio_combined_124__whole_mean_std", "unimodal_text_whole_mean_std_ridge", "test_asr", "delta_ccc", "Reg EarlyRidge vs Text (ASR) dCCC"),
        ("regression", "early_ridge__audio_combined_124__whole_mean_std", "unimodal_audio_combined_ridge", "test_ref", "delta_ccc", "Reg EarlyRidge vs Audio (Ref) dCCC"),
    ]
    y_pos = np.arange(len(boot_sel))
    for i, (tsk, fm, ub, cond, dcol, lbl) in enumerate(boot_sel):
        r = df_boot[(df_boot["task"] == tsk) & (df_boot["fusion_model"] == fm) & (df_boot["unimodal_baseline"] == ub) & (df_boot["condition"] == cond)].iloc[0]
        pt = float(r[dcol])
        lo = float(r[f"{dcol}_ci_low"])
        hi = float(r[f"{dcol}_ci_high"])
        c = SUCCESS if lo > 0 else PRIMARY
        axes[1].errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="o", color=c, ecolor=c, elinewidth=2, capsize=4, markersize=6)
        axes[1].text(hi + 0.015, i, f"{pt:+.3f} [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8)
    axes[1].axvline(0, color=DANGER, linestyle="--", linewidth=1.2)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([b[5] for b in boot_sel], fontsize=8.5)
    axes[1].set_xlim(-0.25, 0.95)
    axes[1].set_title("Official Test Paired Bootstrap Deltas (B=1,000, 95% CI)")
    axes[1].set_xlabel("Delta = Multimodal Fusion - Unimodal Baseline")
    axes[1].grid(axis="x")
    axes[1].invert_yaxis()

    fig.suptitle("Phase 24 Generalization & Paired Bootstrap Significance on Official Test", y=1.03)
    fig.tight_layout()
    fig.savefig(DEPLOYED_VIZ_DIR / "deployed_dev_vs_test_generalization.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    df_cls = pd.read_csv(REPORTS_DIR / "classification_test_metrics.csv")
    df_reg = pd.read_csv(REPORTS_DIR / "regression_test_metrics.csv")
    plot_1_cls_test_comparison(df_cls)
    plot_2_cls_roc_pr_curves()
    plot_3_cls_confusion_matrices(df_cls)
    plot_4_reg_test_comparison(df_reg)
    plot_5_reg_actual_vs_pred(df_reg)
    plot_6_reg_residuals()
    plot_7_dev_vs_test_and_bootstrap(df_cls, df_reg)
    pngs = sorted(DEPLOYED_VIZ_DIR.glob("*.png"))
    print(f"Generated {len(pngs)} deployed PNGs in {DEPLOYED_VIZ_DIR}:")
    for p in pngs:
        print(f"  - {p.name} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
