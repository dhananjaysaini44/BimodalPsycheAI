"""
Unified Research & Deployment Portal Builder for BimodalPsycheAI.

Reads the existing Phase 20 CSS theme and all 19 pre-Phase 21 figures/leaderboards
from ml-training/index.html, then composes a unified ml-training/index.html adding:
  - Deployment-Ready Fusion Executive Summary (Primary & Fallback models for ml-engine/)
  - Phase 21-22 Live Pipeline Readiness (Raw Audio Parity & Faster-Whisper small.en Drift)
  - Phase 23 Final Multimodal Fusion (Classification, Regression, Bootstrap, Progression)
  - Interactive category filter tabs + click-to-zoom lightbox modal (vanilla JS)

Guardrails:
  - 100% relative <img src="visualizations/..."> paths (never outputs/).
  - Train OOF / Dev Ref / Dev ASR metrics ONLY (Official Test split quarantined).
  - Idempotent: safe to re-run at Synchronization Barrier 2.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(r"E:\Projects\BimodalPsycheAI")
ML_ROOT = REPO_ROOT / "ml-training"
INDEX_PATH = ML_ROOT / "index.html"
OUTPUTS_DIR = ML_ROOT / "outputs"
VIS_DIR = ML_ROOT / "visualizations"

CLS_CSV = OUTPUTS_DIR / "multimodal_fusion_v1" / "classification" / "classification_fusion_metrics.csv"
REG_CSV = OUTPUTS_DIR / "multimodal_fusion_v1" / "regression" / "regression_fusion_metrics.csv"
ASR_BENCH_CSV = OUTPUTS_DIR / "asr_eval_v1" / "reports" / "sample_benchmark_summary.csv"
ASR_DRIFT_CSV = OUTPUTS_DIR / "asr_eval_v1" / "drift" / "drift_comparison_table.csv"

ORIGINAL_SECTION_CATEGORIES = {
    "overview": "overview",
    "key-findings": "cross-modality",
    "classification": "text",
    "regression": "text",
    "audio-results": "audio",
    "text-results": "text",
    "methodology": "overview",
    "reproducibility": "overview",
}


def _extract_css(html: str) -> str:
    m = re.search(r"<style>(.*?)</style>", html, flags=re.DOTALL)
    if not m:
        raise RuntimeError("Could not locate <style> block in ml-training/index.html")
    return m.group(1)


def _extract_original_sections(html: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    for sec_id, cat in ORIGINAL_SECTION_CATEGORIES.items():
        pattern = rf'(<section\s+id="{re.escape(sec_id)}"[^>]*>.*?</section>)'
        m = re.search(pattern, html, flags=re.DOTALL)
        if not m:
            raise RuntimeError(f"Could not locate original section '{sec_id}' in ml-training/index.html")
        block = m.group(1)
        # Ensure idempotent data-category attribute
        block = re.sub(
            rf'<section\s+id="{re.escape(sec_id)}"([^>]*)class="section-block"([^>]*)>',
            f'<section id="{sec_id}" data-category="{cat}" class="section-block">',
            block,
            count=1,
        )
        if f'data-category="{cat}"' not in block.splitlines()[0]:
            block = block.replace(f'id="{sec_id}"', f'id="{sec_id}" data-category="{cat}"', 1)
        sections[sec_id] = block
    return sections


def _row(df: pd.DataFrame, model_id: str, condition: str) -> pd.Series:
    sub = df[(df["model_id"] == model_id) & (df["condition"] == condition)]
    if sub.empty:
        raise KeyError(f"Missing row: model_id={model_id}, condition={condition}")
    return sub.iloc[0]


def _build_executive_summary(cls_df: pd.DataFrame, reg_df: pd.DataFrame) -> str:
    reg_prim_ref = _row(reg_df, "early_ridge__audio_combined_124__whole_mean_std", "dev_ref")
    reg_prim_asr = _row(reg_df, "early_ridge__audio_combined_124__whole_mean_std", "dev_asr")
    reg_fall_ref = _row(reg_df, "late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "dev_ref")
    reg_fall_asr = _row(reg_df, "late_convex__audio_combined_ridge__text_whole_mean_std_ridge", "dev_asr")

    cls_prim_ref = _row(cls_df, "early_logreg__whole_median", "dev_ref")
    cls_prim_asr = _row(cls_df, "early_logreg__whole_median", "dev_asr")
    cls_seg_ref = _row(cls_df, "early_logreg__concat_mean", "dev_ref")
    cls_seg_asr = _row(cls_df, "early_logreg__concat_mean", "dev_asr")

    return f"""
    <!-- DEPLOYMENT-READY FUSION EXECUTIVE SUMMARY -->
    <section id="fusion-executive-summary" data-category="overview final-fusion" class="section-block">
        <div class="section-header">
            <h2>Deployment-Ready Fusion Executive Summary (Phase 21&ndash;23)</h2>
            <p>Locked multimodal inference candidates for Priority 4 <code>ml-engine/</code> &mdash; evaluated on Development Reference &amp; Live ASR</p>
        </div>

        <div class="callout callout-warn">
            <strong>Clinical Screening-Support Disclaimer:</strong> BimodalPsycheAI is a research &amp; clinical decision-support screening prototype calibrated on the E-DAIC corpus (Dev N=56 / N=54). Outputs (PHQ-8 severity estimate and binary screening flag &ge; 10) are <strong>not</strong> a standalone clinical diagnosis and must be interpreted by qualified clinicians.
        </div>

        <div class="kpi-grid">
            <div class="kpi-card accent-green">
                <div class="kpi-lbl">Primary Regressor (N=56)</div>
                <div class="kpi-val" style="font-size: 1.25rem;">Early Ridge Fusion</div>
                <div class="kpi-sub">Dev Ref CCC {reg_prim_ref['ccc']:.4f} &middot; Dev ASR CCC {reg_prim_asr['ccc']:.4f}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-lbl">Fallback Regressor (N=56)</div>
                <div class="kpi-val" style="font-size: 1.25rem;">Late Convex (0.10/0.90)</div>
                <div class="kpi-sub">Dev Ref RMSE {reg_fall_ref['rmse']:.2f} &middot; Dev ASR RMSE {reg_fall_asr['rmse']:.2f}</div>
            </div>
            <div class="kpi-card accent-orange">
                <div class="kpi-lbl">Primary Classifier (N=56)</div>
                <div class="kpi-val" style="font-size: 1.25rem;">Early LogReg (Whole)</div>
                <div class="kpi-sub">Dev Ref AUC {cls_prim_ref['roc_auc']:.4f} &middot; Dev ASR AUC {cls_prim_asr['roc_auc']:.4f}</div>
            </div>
            <div class="kpi-card accent-purple">
                <div class="kpi-lbl">3-Seg Classifier (N=54)</div>
                <div class="kpi-val" style="font-size: 1.25rem;">Early LogReg (Concat)</div>
                <div class="kpi-sub">Dev ASR F1 {cls_seg_asr['f1']:.4f} &middot; Dev ASR AUC {cls_seg_asr['roc_auc']:.4f}</div>
            </div>
        </div>

        <div class="card">
            <h3>Locked Production Candidates for <code>ml-engine/</code></h3>
            <table class="benchmark-table">
                <thead>
                    <tr>
                        <th>Role</th>
                        <th>Model ID</th>
                        <th>Modalities &amp; Features</th>
                        <th>Dev Ref (Primary)</th>
                        <th>Dev ASR (small.en)</th>
                        <th>Selection Rationale</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><span class="badge badge-verified">Primary Reg</span></td>
                        <td><code>early_ridge__audio_combined_124__whole_mean_std</code></td>
                        <td>Raw Audio (124-d) + DistilBERT Whole Mean+Std (1536-d)</td>
                        <td>CCC = <strong>{reg_prim_ref['ccc']:.4f}</strong>, RMSE = {reg_prim_ref['rmse']:.2f}</td>
                        <td>CCC = <strong>{reg_prim_asr['ccc']:.4f}</strong>, RMSE = {reg_prim_asr['rmse']:.2f}</td>
                        <td>Peak Dev Ref &amp; Dev ASR CCC, zero missing segments (N=56/56)</td>
                    </tr>
                    <tr>
                        <td><span class="badge badge-text">Fallback Reg</span></td>
                        <td><code>late_convex__audio_combined_ridge__text_whole_mean_std_ridge</code></td>
                        <td>0.10 Audio Ridge + 0.90 Text Ridge</td>
                        <td>CCC = {reg_fall_ref['ccc']:.4f}, RMSE = <strong>{reg_fall_ref['rmse']:.2f}</strong></td>
                        <td>CCC = {reg_fall_asr['ccc']:.4f}, RMSE = <strong>{reg_fall_asr['rmse']:.2f}</strong></td>
                        <td>Highest Train OOF CCC (0.4011) &amp; lowest Dev ASR RMSE</td>
                    </tr>
                    <tr>
                        <td><span class="badge badge-verified">Primary Cls</span></td>
                        <td><code>early_logreg__whole_median</code></td>
                        <td>Raw Audio (124-d) + DistilBERT Whole Median (768-d)</td>
                        <td>F1 = {cls_prim_ref['f1']:.4f}, AUC = <strong>{cls_prim_ref['roc_auc']:.4f}</strong></td>
                        <td>F1 = {cls_prim_asr['f1']:.4f}, AUC = <strong>{cls_prim_asr['roc_auc']:.4f}</strong></td>
                        <td>Full-cohort (N=56/56) ASR-robust discrimination &amp; PR-AUC (0.5189)</td>
                    </tr>
                    <tr>
                        <td><span class="badge badge-n54">3-Seg Cls</span></td>
                        <td><code>early_logreg__concat_mean</code></td>
                        <td>Raw Audio (124-d) + DistilBERT Concat Mean (2304-d)</td>
                        <td>F1 = {cls_seg_ref['f1']:.4f}, AUC = {cls_seg_ref['roc_auc']:.4f}</td>
                        <td>F1 = <strong>{cls_seg_asr['f1']:.4f}</strong>, AUC = <strong>{cls_seg_asr['roc_auc']:.4f}</strong></td>
                        <td>Highest Dev ASR F1 &amp; ROC-AUC when all 3 segments exist (N=54)</td>
                    </tr>
                </tbody>
            </table>
        </div>
    </section>
    """


def _build_live_pipeline_section(asr_bench: pd.DataFrame, asr_drift: pd.DataFrame) -> str:
    small = asr_bench[asr_bench["model"] == "small.en"].iloc[0]
    reg_ref = asr_drift[(asr_drift["task"] == "regression") & (asr_drift["representation"] == "whole__mean_std") & (asr_drift["source"] == "Reference")].iloc[0]
    reg_asr = asr_drift[(asr_drift["task"] == "regression") & (asr_drift["representation"] == "whole__mean_std") & (asr_drift["source"] == "ASR")].iloc[0]
    cls_ref = asr_drift[(asr_drift["task"] == "classification") & (asr_drift["representation"] == "whole__median") & (asr_drift["source"] == "Reference")].iloc[0]
    cls_asr = asr_drift[(asr_drift["task"] == "classification") & (asr_drift["representation"] == "whole__median") & (asr_drift["source"] == "ASR")].iloc[0]

    return f"""
    <!-- PHASE 21-22 LIVE PIPELINE READINESS -->
    <section id="live-pipeline-readiness" data-category="live-asr" class="section-block">
        <div class="section-header">
            <h2>Phase 21&ndash;22: Live Pipeline Readiness (Raw Audio &amp; ASR Drift)</h2>
            <p>Validating end-to-end feature extraction from raw <code>.wav</code> audio and Faster-Whisper CPU transcription</p>
        </div>

        <div class="card">
            <p>To eliminate dependency on precomputed E-DAIC OpenSMILE 2.3.0 CSVs and manual transcripts, Phase 21 verified live raw-audio extraction (<code>librosa</code> 78-d MFCC + <code>openSMILE</code> 46-d eGeMAPS = 124-d), and Phase 22 benchmarked Faster-Whisper (<code>tiny.en</code>, <code>base.en</code>, <code>small.en</code>). Selected <strong><code>small.en</code></strong> achieves Mean WER = <strong>{small['mean_wer']:.4f}</strong> (Median {small['median_wer']:.4f}), RTF = {small['mean_rtf']:.4f}, Peak RSS = {small['peak_rss_mb']:.1f} MB, while preserving DistilBERT discrimination (Whole Median ROC-AUC: {cls_ref['roc_auc']:.4f} Ref &rarr; {cls_asr['roc_auc']:.4f} ASR; Whole Mean+Std CCC: {reg_ref['ccc']:.4f} Ref &rarr; {reg_asr['ccc']:.4f} ASR).</p>
        </div>

        <div class="grid-2">
            <div class="figure-box">
                <img src="visualizations/fusion/phase21_raw_audio_parity_comparison.png" alt="Phase 21 Raw Audio Parity Comparison" loading="lazy">
                <div class="figure-caption"><strong>Fig 21.1:</strong> Precomputed Phase 9 vs. Live Raw WAV Phase 21 parity across MFCC (78-d), eGeMAPS (46-d), and Combined (124-d) with 95% bootstrap CIs (Dev N=56).</div>
            </div>
            <div class="figure-box">
                <img src="visualizations/fusion/phase22_asr_benchmark_and_drift.png" alt="Phase 22 ASR Benchmark and Drift" loading="lazy">
                <div class="figure-caption"><strong>Fig 22.1:</strong> Faster-Whisper CPU WER/RTF/RAM trade-off and downstream DistilBERT Reference vs. <code>small.en</code> ASR drift.</div>
            </div>
        </div>
    </section>
    """


def _build_final_fusion_section() -> str:
    return """
    <!-- PHASE 23 FINAL MULTIMODAL FUSION -->
    <section id="final-fusion" data-category="final-fusion" class="section-block">
        <div class="section-header">
            <h2>Phase 23: Final Multimodal Fusion &amp; End-to-End Trajectory</h2>
            <p>Early fusion, late convex/meta-learning, neural baselines, paired bootstrap CIs, and full project progression</p>
        </div>

        <div class="grid-2">
            <div class="figure-box">
                <img src="visualizations/fusion/phase23_classification_fusion_comparison.png" alt="Phase 23 Classification Fusion Comparison" loading="lazy">
                <div class="figure-caption"><strong>Fig 23.1:</strong> Classification fusion comparison (Train OOF, Dev Ref, Dev ASR) across Unimodal, Early Fusion, Late Fusion, and Bottleneck MLP (F1, ROC-AUC, PR-AUC).</div>
            </div>
            <div class="figure-box">
                <img src="visualizations/fusion/phase23_classification_roc_pr_curves.png" alt="Phase 23 Classification ROC and PR Curves" loading="lazy">
                <div class="figure-caption"><strong>Fig 23.2:</strong> Dev Ref &amp; Dev ASR ROC and Precision-Recall curves for locked Early LogReg candidates vs. unimodal baselines.</div>
            </div>
        </div>

        <div class="grid-2">
            <div class="figure-box">
                <img src="visualizations/fusion/phase23_classification_confusion_matrices.png" alt="Phase 23 Classification Confusion Matrices" loading="lazy">
                <div class="figure-caption"><strong>Fig 23.3:</strong> Dev Ref &amp; Dev ASR confusion matrices for <code>early_logreg__whole_median</code> (N=56) and <code>early_logreg__concat_mean</code> (N=54).</div>
            </div>
            <div class="figure-box">
                <img src="visualizations/fusion/phase23_regression_fusion_comparison.png" alt="Phase 23 Regression Fusion Comparison" loading="lazy">
                <div class="figure-caption"><strong>Fig 23.4:</strong> Regression fusion comparison (Train OOF, Dev Ref, Dev ASR) for Lin's CCC &amp; RMSE across classical fusion and CCC-MLP (Train OOF only).</div>
            </div>
        </div>

        <div class="grid-2">
            <div class="figure-box">
                <img src="visualizations/fusion/phase23_regression_actual_vs_predicted.png" alt="Phase 23 Regression Actual vs Predicted" loading="lazy">
                <div class="figure-caption"><strong>Fig 23.5:</strong> Actual vs. Predicted PHQ-8 scatter plots for Primary Early Ridge and Fallback Late Convex on Dev Ref &amp; Dev ASR, highlighting [0, 24] clinical bounds.</div>
            </div>
            <div class="figure-box">
                <img src="visualizations/fusion/phase23_regression_residuals.png" alt="Phase 23 Regression Residuals" loading="lazy">
                <div class="figure-caption"><strong>Fig 23.6:</strong> Residual distributions (<code>y_true - y_pred</code>) and error-by-clinical-severity diagnostics on Dev Ref &amp; Dev ASR.</div>
            </div>
        </div>

        <div class="grid-2">
            <div class="figure-box">
                <img src="visualizations/fusion/phase23_paired_bootstrap_deltas.png" alt="Phase 23 Paired Bootstrap Deltas" loading="lazy">
                <div class="figure-caption"><strong>Fig 23.7:</strong> Paired bootstrap differences (&Delta; = Fusion &minus; Best Unimodal, 95% CI, B=1,000) for Classification (F1, AUC) and Regression (CCC, RMSE).</div>
            </div>
            <div class="figure-box">
                <img src="visualizations/fusion/end_to_end_modality_progression.png" alt="End-to-End Modality Progression" loading="lazy">
                <div class="figure-caption"><strong>Fig 23.8:</strong> End-to-end BimodalPsycheAI trajectory from Classical Audio (Phase 9) through Deep Audio, TF-IDF, MiniLM, DistilBERT, Live Audio/ASR, to Final Fusion (Phase 23).</div>
            </div>
        </div>
    </section>
    """


EXTRA_CSS = """
        .filter-bar {
            background: white;
            border-bottom: 1px solid var(--border);
            padding: 0.65rem 1rem;
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 0.5rem;
            position: sticky;
            top: 0;
            z-index: 1001;
            box-shadow: var(--shadow-sm);
        }
        .filter-btn {
            border: 1px solid var(--border);
            background: #f8fafc;
            color: var(--text-main);
            padding: 0.45rem 0.95rem;
            border-radius: 999px;
            font-size: 0.88rem;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .filter-btn:hover {
            background: #e2e8f0;
        }
        .filter-btn.active {
            background: var(--primary);
            color: white;
            border-color: var(--primary);
        }
        .figure-box img {
            cursor: zoom-in;
            transition: transform 0.15s ease;
        }
        .figure-box img:hover {
            transform: scale(1.01);
        }
        .lightbox-modal {
            display: none;
            position: fixed;
            inset: 0;
            background: rgba(15, 23, 42, 0.88);
            z-index: 2000;
            justify-content: center;
            align-items: center;
            padding: 2rem;
            cursor: zoom-out;
        }
        .lightbox-modal.open {
            display: flex;
        }
        .lightbox-content {
            max-width: 94vw;
            max-height: 90vh;
            text-align: center;
        }
        .lightbox-content img {
            max-width: 100%;
            max-height: 82vh;
            border-radius: 8px;
            box-shadow: var(--shadow-lg);
            background: white;
        }
        .lightbox-caption {
            color: #e2e8f0;
            margin-top: 0.75rem;
            font-size: 0.95rem;
        }
"""

INTERACTIVE_JS = r"""
<div id="lightboxModal" class="lightbox-modal" role="dialog" aria-modal="true" aria-label="Image Preview">
    <div class="lightbox-content">
        <img id="lightboxImg" src="" alt="">
        <div id="lightboxCaption" class="lightbox-caption"></div>
    </div>
</div>
<script>
(function () {
    const buttons = document.querySelectorAll('.filter-btn');
    const sections = document.querySelectorAll('section.section-block');

    buttons.forEach(btn => {
        btn.addEventListener('click', () => {
            buttons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const filter = btn.getAttribute('data-filter');
            sections.forEach(sec => {
                if (filter === 'all') {
                    sec.style.display = '';
                } else {
                    const cats = (sec.getAttribute('data-category') || '').split(/\s+/);
                    sec.style.display = cats.includes(filter) ? '' : 'none';
                }
            });
        });
    });

    const modal = document.getElementById('lightboxModal');
    const modalImg = document.getElementById('lightboxImg');
    const modalCap = document.getElementById('lightboxCaption');

    document.querySelectorAll('.figure-box img').forEach(img => {
        img.addEventListener('click', () => {
            modalImg.src = img.getAttribute('src');
            modalImg.alt = img.getAttribute('alt') || '';
            const figBox = img.closest('.figure-box');
            const cap = figBox ? figBox.querySelector('.figure-caption') : null;
            modalCap.textContent = cap ? cap.textContent : (img.alt || '');
            modal.classList.add('open');
        });
    });

    modal.addEventListener('click', () => modal.classList.remove('open'));
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') modal.classList.remove('open');
    });
})();
</script>
"""


def _validate_html_images(html: str) -> None:
    imgs = re.findall(r'<img\s+[^>]*src="([^"]+)"', html)
    if not imgs:
        raise RuntimeError("No <img> tags found in generated HTML")
    for src in imgs:
        if not src.startswith("visualizations/") or "outputs/" in src:
            raise RuntimeError(f"Invalid image path (must be relative under visualizations/): {src}")
        disk_path = ML_ROOT / src
        if not disk_path.exists():
            raise FileNotFoundError(f"Referenced image does not exist on disk: {disk_path}")
    print(f"Validated {len(imgs)} image references (100% relative under visualizations/).")


def build_unified_index(output_path: Path = INDEX_PATH) -> Path:
    """Build the unified ml-training/index.html preserving all 19 pre-Phase 21 figures + 10 fusion figures."""
    raw_html = INDEX_PATH.read_text(encoding="utf-8")
    base_css = _extract_css(raw_html)
    orig = _extract_original_sections(raw_html)

    cls_df = pd.read_csv(CLS_CSV)
    reg_df = pd.read_csv(REG_CSV)
    asr_bench = pd.read_csv(ASR_BENCH_CSV)
    asr_drift = pd.read_csv(ASR_DRIFT_CSV)

    exec_summary = _build_executive_summary(cls_df, reg_df)
    live_pipeline = _build_live_pipeline_section(asr_bench, asr_drift)
    final_fusion = _build_final_fusion_section()

    unified_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BimodalPsycheAI &mdash; Unified Multimodal Depression Detection Benchmark (Phases 9&ndash;23)</title>
    <style>{base_css}{EXTRA_CSS}</style>
</head>
<body>

<header>
    <h1>BimodalPsycheAI: Multimodal Depression Detection Benchmark</h1>
    <p>Unified Forensic Evaluation &amp; Deployment Portal across Voice/Audio, Conversational Text, Live ASR, and Multimodal Fusion on the E-DAIC Benchmark</p>
    <div class="quarantine-banner">
        Official Test Split (n=56) Quarantined &middot; All Reported Results are Train OOF &amp; Development Split (n=56 / n=54 matched)
    </div>
</header>

<div class="filter-bar" role="navigation" aria-label="Dashboard Section Filter">
    <button class="filter-btn active" data-filter="all">All</button>
    <button class="filter-btn" data-filter="overview">Overview</button>
    <button class="filter-btn" data-filter="audio">Audio</button>
    <button class="filter-btn" data-filter="text">Text</button>
    <button class="filter-btn" data-filter="cross-modality">Cross-Modality</button>
    <button class="filter-btn" data-filter="live-asr">Live Audio &amp; ASR</button>
    <button class="filter-btn" data-filter="final-fusion">Final Fusion</button>
</div>

<div class="container">
{exec_summary}
{orig['overview']}
{orig['key-findings']}
{live_pipeline}
{final_fusion}
{orig['classification']}
{orig['regression']}
{orig['audio-results']}
{orig['text-results']}
{orig['methodology']}
{orig['reproducibility']}
</div>

<footer>
    <p><strong>BimodalPsycheAI Benchmark Suite</strong> &middot; Unified Research &amp; Deployment Portal (Phases 9&ndash;23)</p>
    <p style="margin-top: 0.5rem; opacity: 0.8;">Static, Self-Contained Research Dashboard &middot; Evaluated on USC ICT E-DAIC (Test Split Quarantined)</p>
</footer>

{INTERACTIVE_JS}
</body>
</html>
"""
    _validate_html_images(unified_html)
    output_path.write_text(unified_html, encoding="utf-8")
    print(f"Wrote unified portal: {output_path}")
    return output_path


if __name__ == "__main__":
    build_unified_index()
