"""
Phase 24 Stage 3: Add the 'Deployed Models' tab to ml-training/index.html.

Preserves all existing tabs, sections, and 29 image references untouched, and inserts
the 'Deployed Models' filter button and section with Official Test Ref & ASR tables,
production architecture summary, clinical screening-support disclaimer, and all 7
tracked PNGs under visualizations/deployed/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import DATASET_DIR, OUTPUTS_DIR

ROOT = CODE_DIR.parent
INDEX_PATH = ROOT / "index.html"
REPORTS_DIR = OUTPUTS_DIR / "multimodal_final_test_v1" / "reports"
ASR_SUMMARY_PATH = DATASET_DIR / "multimodal_final_test_v1" / "asr" / "test_asr_summary.json"
DEPLOYED_VIZ_DIR = ROOT / "visualizations" / "deployed"


def _build_deployed_section(
    df_cls: pd.DataFrame, df_reg: pd.DataFrame, asr_sum: dict
) -> str:
    cls_rows_html = []
    for _, r in df_cls.iterrows():
        cls_rows_html.append(
            f"<tr>"
            f"<td><code>{r['model_id']}</code></td>"
            f"<td>{r['family']}</td>"
            f"<td><code>{r['condition']}</code></td>"
            f"<td>{int(r['n_samples'])}</td>"
            f"<td><strong>{r['f1']:.4f}</strong></td>"
            f"<td>{r['roc_auc']:.4f}</td>"
            f"<td>{r['pr_auc']:.4f}</td>"
            f"<td>{r['balanced_accuracy']:.4f}</td>"
            f"<td>{int(r['tn'])}/{int(r['fp'])}/{int(r['fn'])}/{int(r['tp'])}</td>"
            f"</tr>"
        )

    reg_rows_html = []
    for _, r in df_reg.iterrows():
        reg_rows_html.append(
            f"<tr>"
            f"<td><code>{r['model_id']}</code></td>"
            f"<td>{r['family']}</td>"
            f"<td><code>{r['condition']}</code></td>"
            f"<td>{int(r['n_samples'])}</td>"
            f"<td><strong>{r['ccc']:.4f}</strong></td>"
            f"<td>{r['rmse']:.4f}</td>"
            f"<td>{r['rmse_clamped_0_24']:.4f}</td>"
            f"<td>{r['mae']:.4f}</td>"
            f"<td>{r['pearson_r']:.4f}</td>"
            f"<td>{r['spread_ratio']:.4f}</td>"
            f"</tr>"
        )

    imgs = [
        ("visualizations/deployed/deployed_classification_test_comparison.png", "Fig 24.1: Official Test Classification (Ref vs. ASR) — Multimodal Fusion vs. Unimodal Baselines."),
        ("visualizations/deployed/deployed_classification_roc_pr_curves.png", "Fig 24.2: Deployed Classification ROC & Precision-Recall Curves on Official Test (Ref & ASR)."),
        ("visualizations/deployed/deployed_classification_confusion_matrices.png", "Fig 24.3: Deployed Classification Confusion Matrices (Early LogReg Whole Median N=56 & Concat Mean N=45/46)."),
        ("visualizations/deployed/deployed_regression_test_comparison.png", "Fig 24.4: Official Test Regression (N=56, Unclipped) — Lin's CCC and RMSE Comparison."),
        ("visualizations/deployed/deployed_regression_actual_vs_predicted.png", "Fig 24.5: Actual vs. Predicted PHQ_Score (Unclipped Primary & [0, 24] Clinical Range) on Official Test."),
        ("visualizations/deployed/deployed_regression_residuals.png", "Fig 24.6: Deployed Regression Residual Distribution & Error-by-Severity Diagnostics (Official Test N=56)."),
        ("visualizations/deployed/deployed_dev_vs_test_generalization.png", "Fig 24.7: Dev (Phase 23) vs. Official Test (Phase 24) Generalization & Paired Bootstrap Deltas (B=1,000)."),
    ]
    for rel, _ in imgs:
        assert (ROOT / rel).exists(), f"Missing deployed visualization: {ROOT / rel}"

    fig_cards = "\n".join(
        f"""            <div class="figure-box">
                <img src="{rel}" alt="{cap}" loading="lazy">
                <div class="figure-caption">{cap}</div>
            </div>"""
        for rel, cap in imgs
    )

    return f"""
    <!-- PHASE 24: DEPLOYED MODELS (ONE-TIME OFFICIAL TEST EVALUATION) -->
    <section id="deployed-models" data-category="deployed-models" class="section-block">
        <div class="section-header">
            <h2>Phase 24: Deployed Models &mdash; One-Time Official Test Evaluation (N=56)</h2>
            <p>Locked Phase 23 models refitted strictly on <code>Train + Dev</code> (N=219 full / N=211 complete-segment) and evaluated once on Official E-DAIC Test (N=56)</p>
        </div>

        <div class="callout" style="margin-bottom: 1.5rem; border-left: 4px solid #d62728; background: #fef2f2;">
            <strong>Clinical Screening-Support Disclaimer &amp; Zero-Leakage Governance:</strong>
            These deployed models provide probabilistic depressive-symptom screening support (PHQ-8 severity estimation &amp; PHQ_Binary &ge; 10 risk flagging) and are <em>not</em> standalone diagnostic instruments.
            All scalers, Platt calibrators, and decision thresholds (&tau;*) were calibrated strictly via 5-fold OOF inside <code>Train + Dev</code> with <code>test_pids_in_training = 0</code> and <code>&lt; 1e-7</code> <code>.joblib</code> reload parity.
        </div>

        <div class="kpi-grid" style="margin-bottom: 1.5rem;">
            <div class="kpi-card">
                <div class="kpi-label">Test ASR Quality (small.en)</div>
                <div class="kpi-value">{asr_sum['mean_wer']:.4f} WER</div>
                <div class="kpi-sub">CER {asr_sum['mean_cer']:.4f} &middot; RTF {asr_sum['mean_rtf']:.4f} &middot; {asr_sum['n_empty']} empty</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Primary Cls (Whole Med, N=56)</div>
                <div class="kpi-value">0.6977 F1</div>
                <div class="kpi-sub">Test ASR (AUC 0.8552) &middot; Test Ref 0.6275 F1 (AUC 0.8009)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Long-Session Cls (Concat, K&ge;3)</div>
                <div class="kpi-value">0.6667 F1</div>
                <div class="kpi-sub">Test Ref N=45 (AUC 0.8548) &middot; Test ASR N=46 0.6471 F1</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Primary Reg (Early Ridge, N=56)</div>
                <div class="kpi-value">0.5330 CCC</div>
                <div class="kpi-sub">Test Ref (RMSE 5.6255) &middot; Test ASR 0.4495 CCC (RMSE 6.5527)</div>
            </div>
        </div>

        <div class="card" style="margin-bottom: 1.5rem;">
            <h3>Official Test Classification Results (PHQ_Binary &ge; 10)</h3>
            <div style="overflow-x: auto;">
                <table class="benchmark-table">
                    <thead>
                        <tr>
                            <th>Model ID</th><th>Family</th><th>Condition</th><th>N</th>
                            <th>F1</th><th>ROC-AUC</th><th>PR-AUC</th><th>Bal. Acc</th><th>TN/FP/FN/TP</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(cls_rows_html)}
                    </tbody>
                </table>
            </div>
        </div>

        <div class="card" style="margin-bottom: 1.5rem;">
            <h3>Official Test Regression Results (PHQ_Score, Unclipped Primary &amp; [0, 24] Display-Clamped RMSE)</h3>
            <div style="overflow-x: auto;">
                <table class="benchmark-table">
                    <thead>
                        <tr>
                            <th>Model ID</th><th>Family</th><th>Condition</th><th>N</th>
                            <th>Lin's CCC</th><th>RMSE</th><th>RMSE [0,24]</th><th>MAE</th><th>Pearson r</th><th>Spread Ratio</th>
                        </tr>
                    </thead>
                    <tbody>
                        {"".join(reg_rows_html)}
                    </tbody>
                </table>
            </div>
        </div>

        <div class="grid-2">
{fig_cards}
        </div>
    </section>
"""


def main() -> None:
    html = INDEX_PATH.read_text(encoding="utf-8")
    # Remove any previous deployed-models insertion if re-run idempotently
    marker_start = "    <!-- PHASE 24: DEPLOYED MODELS (ONE-TIME OFFICIAL TEST EVALUATION) -->"
    if marker_start in html:
        start_idx = html.index(marker_start)
        end_idx = html.index("</section>", start_idx) + len("</section>")
        html = html[:start_idx] + html[end_idx:]
    btn_tag = '    <button class="filter-btn" data-filter="deployed-models">Deployed Models</button>\n'
    html = html.replace(btn_tag, "")

    # Insert button in filter-bar
    anchor_btn = '    <button class="filter-btn" data-filter="final-fusion">Final Fusion</button>'
    assert anchor_btn in html, "Could not find Final Fusion filter button"
    html = html.replace(anchor_btn, anchor_btn + "\n" + btn_tag.rstrip("\n"), 1)

    # Insert section right before closing container/lightboxModal
    df_cls = pd.read_csv(REPORTS_DIR / "classification_test_metrics.csv")
    df_reg = pd.read_csv(REPORTS_DIR / "regression_test_metrics.csv")
    asr_sum = json.loads(ASR_SUMMARY_PATH.read_text(encoding="utf-8"))
    section_html = _build_deployed_section(df_cls, df_reg, asr_sum)

    anchor_sec = '    <!-- DEPLOYMENT-READY FUSION EXECUTIVE SUMMARY -->'
    assert anchor_sec in html, "Could not find fusion-executive-summary anchor"
    html = html.replace(anchor_sec, section_html + "\n" + anchor_sec, 1)

    INDEX_PATH.write_text(html, encoding="utf-8")
    print(f"Updated {INDEX_PATH} with Deployed Models tab and 7 deployed PNGs.")


if __name__ == "__main__":
    main()
