"""Generate comprehensive root report.md from Stage 1 catalog JSON."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parents[3]
AUDIT_DIR = REPO_ROOT / "ml-training" / "outputs" / "documentation_audit_v1"


def _group_by_folder(files: List[Dict[str, Any]], root_prefix: str) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for item in sorted(files, key=lambda x: x["path"]):
        rel = item["path"][len(root_prefix):].lstrip("/")
        if "/" in rel:
            folder = root_prefix + "/" + rel.rsplit("/", 1)[0] + "/"
        else:
            folder = root_prefix + "/ (root)"
        grouped[folder].append(item)
    return dict(sorted(grouped.items()))


def _augment_documentation_v1(code_files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    existing = {f["path"] for f in code_files}
    doc_dir = REPO_ROOT / "ml-training" / "code" / "documentation_v1"
    descs = {
        "__init__.py": "Tracked documentation_v1 package initialization for root report.md and report.html builders.",
        "build_report_md.py": "Generates root report.md cataloging every ml-engine/ and ml-training/ folder, file, disk footprint, and deployment map.",
        "build_report_html.py": "Builds unified PDF-exportable root report.html combining methodology.md (Sections 1-26), Section 27 Priority 4 summary, KaTeX math, and all 42 inline PNGs.",
    }
    out = list(code_files)
    if doc_dir.exists():
        for p in sorted(doc_dir.glob("*.py")):
            rel = f"ml-training/code/documentation_v1/{p.name}"
            if rel not in existing:
                out.append({
                    "path": rel,
                    "tracked": False,
                    "size_bytes": p.stat().st_size,
                    "key_symbols": [],
                    "description": descs.get(p.name, f"Documentation builder module ({p.name})."),
                })
    return out


def main() -> None:
    rc = json.loads((AUDIT_DIR / "repo_full_catalog.json").read_text(encoding="utf-8"))
    fp = rc["top_level_footprints"]
    gl = rc["git_ls_files_counts"]
    me = rc["ml_engine"]
    mt = rc["ml_training"]
    cpu = rc["cpu_benchmark_metrics"]

    code_files = _augment_documentation_v1(mt["code_files"])
    total_tracked = sum(gl.values()) if isinstance(gl, dict) else 399

    lines: List[str] = []
    a = lines.append

    a("# BimodalPsycheAI — Comprehensive Repository, ML Research & Production Deployment Report")
    a("")
    a("> **Audit Date**: 2026-12-01 | **Scope**: Full repository (`frontend/`, `backend/`, `ml-engine/`, `ml-training/`, `docs/`, root configs) | **E-DAIC Governance**: Official Test split (`N=56`) evaluated once in Phase 24 (`test_pids_in_training = 0`); zero participant IDs, individual PHQ-8 scores, or raw transcript excerpts exposed.")
    a("")

    # Section 1
    a("## 1. Project Overview & Deployment Readiness Summary")
    a("")
    a("**BimodalPsycheAI** is a dual-pathway clinical depression screening-support platform combining interactive questionnaire screening (PHQ-8) with bimodal voice-first conversational analysis (124-d acoustic MFCC + eGeMAPS, participant-only `faster-whisper-small.en` ASR, frozen `distilbert-base-uncased`, and Phase 24 Early/Late multimodal fusion). Both **Phase 24** (one-time `Train+Dev -> Official Test` evaluation) and **Priority 4** (`ml-engine/` CPU inference deployment) are complete; **Priority 5** (`backend/` <-> `frontend/` full-stack wiring) is intentionally deferred until frontend/backend integration resumes.")
    a("")
    a("### Priority 1–6 Completion Matrix")
    a("")
    a("| Priority / Phase | Scope | Status | Key Outcome |")
    a("|:---|:---|:---|:---|")
    a("| **Phases 1–18C** | Acoustic & text representation research on E-DAIC | Complete | Frozen DistilBERT (`whole__median`, `concat__mean`, `whole__mean_std`, `middle__mean`) selected over SBERT/TF-IDF/trainable attention |")
    a("| **Priority 1 (Phase 21)** | Raw-Audio Feature Parity (`raw_audio_parity_v1/`) | Complete | Live `librosa` MFCC (78-d) + `openSMILE` eGeMAPS (46-d) = 124-d parity verified (`Dev AUC = 0.7008`) |")
    a("| **Priority 2 (Phase 22)** | Participant-Only ASR Evaluation (`asr_eval_v1/`) | Complete | `Systran/faster-whisper-small.en` CPU `int8` (`Dev Mean WER = 0.2191`, `RTF = 0.1027`, `655.2 MB` peak RSS) |")
    a("| **Priority 3 (Phase 23)** | Unimodal Freeze & Multimodal Fusion (`multimodal_fusion_v1/`) | Complete | `early_ridge` (`Dev Ref CCC = 0.4400`, `Dev ASR CCC = 0.5496`); `early_logreg` (`Dev ASR F1 = 0.4800`, `AUC = 0.7302`) |")
    a("| **Phase 24** | One-Time Held-Out Test (`Train+Dev -> Test N=56`) | Complete | `early_logreg__whole_median` Test ASR **F1 = 0.6977, AUC = 0.8552**; `early_logreg__concat_mean` Test Ref **F1 = 0.6667, AUC = 0.8548**; `early_ridge` Test Ref **CCC = 0.5330** (`5.6255` RMSE), Test ASR **CCC = 0.4495**; `late_convex` Test ASR **RMSE = 6.3843** |")
    a("| **Priority 4** | `ml-engine/` CPU Inference, Contract & `api_report.md` | Complete | 7 FastAPI routes live (`MlAnalysisClient` strict 4-field DTO parity), 8 `.joblib` models (`reload_diff = 0.0`), `0.3955 s` `/fusion/multimodal` latency, `1,401.68 MB` peak RSS, **6/6** `ml-engine` + **160/160** `ml-training` tests passing |")
    a("| **Priority 5** | Full-Stack `backend/` <-> `frontend/` <-> `ml-engine/` Wiring & Docker | **Deferred** | Pending frontend/backend integration; note `.gitignore` should include `ml-engine/models/*.joblib` & `manifest.json`, and `docker-compose.yml` port `5000` vs `8080` alignment |")
    a("| **Priority 6** | Production Hardening & Release Packaging | Pending | Follows Priority 5 |")
    a("")

    # Section 2
    a("## 2. Complete Repository Structure")
    a("")
    a(f"- **Git-Tracked Files**: `{total_tracked}` total (`ml-training`: `{gl.get('ml-training', 0)}`, `backend`: `{gl.get('backend', 0)}`, `frontend`: `{gl.get('frontend', 0)}`, `docs`: `{gl.get('docs', 0)}`, `ml-engine`: `{gl.get('ml-engine', 0)}`, root: `{gl.get('root', 0)}`).")
    a(f"- **Actual Disk Footprints**: `ml-training/` **{fp['ml-training']['size_mb']:,.2f} MB** ({fp['ml-training']['total_files']:,} files; dominated by `.gitignored` `edaic-woz/`, `outputs/`, `dataset/`), `frontend/` **{fp['frontend']['size_mb']:,.2f} MB** ({fp['frontend']['total_files']:,} files; `node_modules/` + 21 MP4s in `public/`), `.git/` **{fp['.git']['size_mb']:,.2f} MB** ({fp['.git']['total_files']} files), `docs/` **{fp['docs']['size_mb']:,.2f} MB** ({fp['docs']['total_files']} files), `backend/` **{fp['backend']['size_mb']:,.2f} MB** ({fp['backend']['total_files']} files), `ml-engine/` **{fp['ml-engine']['size_mb']:,.2f} MB** ({fp['ml-engine']['total_files']} files), root files **{fp.get('root_files', {}).get('size_mb', 0.17):.2f} MB**.")
    a("")
    a("```text")
    a("BimodalPsycheAI/")
    a("├── .gitignore                     [tracked] Excludes dataset/, edaic-woz/, outputs/, node_modules/, .next/, target/, project.md")
    a("├── README.md                      [tracked] Root project documentation")
    a("├── docker-compose.yml             [tracked] Compose definition (backend:5000, ml-engine:8000; Dockerfiles pending Priority 5)")
    a("├── report.md                      [tracked] This exhaustive repository, ml-engine/, and ml-training/ catalog")
    a("├── report.html                    [tracked] Unified PDF-exportable technical report (Sections 1-27 + 42 inline PNGs)")
    a("├── project.md                     [ignored] Local working roadmap & task tracker")
    a("├── docs/                          [tracked] 12 architecture, API, and design documents (5.48 MB)")
    a("├── frontend/                      [tracked] Next.js 16.3.2 / React 19.2.8 / TS 5 UI + 21 MP4s in public/ (814.47 MB total)")
    a("├── backend/                       [tracked] Spring Boot 4.1.1 / Java 27 / MySQL 8 REST API & MlAnalysisClient (0.84 MB)")
    a("├── ml-engine/                     [tracked+models] FastAPI CPU inference engine (29 non-cache files, 0.52 MB)")
    a("│   ├── api_report.md              [tracked] Endpoint contracts, schemas, pipeline & CPU benchmark reference")
    a("│   ├── app/                       [tracked] FastAPI main.py, routers/, services/, schemas/, orchestrator/")
    a("│   ├── models/                    [artifacts] 8 Phase 24 .joblib models + manifest.json + tracked README.md")
    a("│   └── tests/                     [tracked] test_ml_engine_priority4.py (6/6 passing)")
    a("└── ml-training/                   [tracked+ignored] E-DAIC research & training workspace (254,214.43 MB local total)")
    a("    ├── code/                      [tracked] 25+ packages/folders, 159+ non-cache files (Phases 1-24 + documentation_v1/)")
    a("    ├── benchmarks/                [tracked] 3 summary benchmark CSVs")
    a("    ├── visualizations/            [tracked] 42 PNGs across audio/ (7), text/ (16), comparison/ (2), fusion/ (10), deployed/ (7)")
    a("    ├── dataset/                   [ignored] 866 files, 2,667.55 MB")
    a("    ├── outputs/                   [ignored] 14,316 files, 4,542.81 MB")
    a("    └── edaic-woz/                 [ignored] Raw E-DAIC corpus (5,516 files, 246,987.29 MB)")
    a("```")
    a("")

    # Section 3
    a("## 3. Application Services Overview")
    a("")
    a("### Frontend (`frontend/`)")
    a("- **Tech Stack**: Next.js 16.3.2, React 19.2.8, TypeScript 5, Tailwind CSS v4 (`814.47 MB` incl. `node_modules/` and `323.24 MB` across 21 MP4s in `public/`).")
    a("- **Readiness**: UI, auth, dashboard, and assessment pages implemented; defaults `NEXT_PUBLIC_API_URL` to `http://localhost:8080` (`Dockerfile` deferred to Priority 5).")
    a("")
    a("### Backend (`backend/`)")
    a("- **Tech Stack**: Spring Boot 4.1.1, Java 27, MySQL 8, `MlAnalysisClient` (`JdkClientHttpRequestFactory`, `fail-on-unknown-properties=true`).")
    a("- **Readiness**: Full REST API, JWT+OTP auth, AES encryption, audio storage, and `MlAnalysisClient` implemented (`Dockerfile` & port `5000` vs `8080` alignment deferred to Priority 5).")
    a("")
    a("### ML Engine (`ml-engine/`) — Live CPU-Ready (Priority 4 Complete)")
    a("- **Tech Stack**: FastAPI `0.123.10`, Uvicorn, `opensmile 2.6.0`, `librosa 0.11.0`, `faster-whisper 1.2.1` (`small.en` `int8`), `transformers 5.17.0` (`distilbert-base-uncased` CPU), `scikit-learn 1.5.2`.")
    a("- **Contract & Performance**: See [ml-engine/api_report.md](ml-engine/api_report.md) for all 7 endpoints. Measured on CPU (`bert_device=cpu`, synthetic 10s WAV): startup **`{cpu['startup_load_sec']:.4f} s`**, audio 124-d **`{cpu['audio_extraction_sec']:.4f} s`**, Faster-Whisper ASR **`{cpu['faster_whisper_asr_sec']:.4f} s`**, DistilBERT **`{cpu['distilbert_encoding_sec']:.4f} s`**, end-to-end `/fusion/multimodal` **`{cpu['end_to_end_fusion_with_text_sec']:.4f} s`**, peak RSS **`{cpu['peak_rss_mb']:.2f} MB`**.")
    a("")

    # Section 4: Exhaustive ml-engine/
    a("## 4. Exhaustive `ml-engine/` Folder & File Reference")
    a("")
    a(f"Cataloged **{me['non_cache_file_count']}** non-cache files in `ml-engine/` (`{me['total_size_mb']:.4f} MB`, excluding `{me['pycache_file_count']}` `__pycache__` `.pyc` files):")
    a("")
    for folder, items in _group_by_folder(me["files"], "ml-engine").items():
        a(f"### `{folder}`")
        a("")
        a("| File | Tracked | Size (B) | Key Symbols | Description |")
        a("|:---|:---:|---:|:---|:---|")
        for it in items:
            trk = "Yes" if it.get("tracked") else "No"
            syms = ", ".join(f"`{s}`" for s in it.get("key_symbols", [])[:5]) or "—"
            desc = str(it.get("description", "")).replace("|", "\\|")
            a(f"| `{it['path']}` | {trk} | {it.get('size_bytes', 0):,} | {syms} | {desc} |")
        a("")

    # Section 5: Exhaustive ml-training/
    a("## 5. Exhaustive `ml-training/` Folder & File Reference")
    a("")
    all_viz = [v for items in mt["visualizations"].values() for v in items]
    a(f"Cataloged **{len(mt['top_level_files'])}** top-level files, **{len(code_files)}** non-cache files in `ml-training/code/`, **{len(mt['benchmarks'])}** benchmark CSVs, and **{len(all_viz)}** PNGs in `ml-training/visualizations/`.")
    a("")
    a("### 5.1 Top-Level `ml-training/` Files")
    a("")
    a("| File | Tracked | Size (B) | Description |")
    a("|:---|:---:|---:|:---|")
    for it in sorted(mt["top_level_files"], key=lambda x: x["path"]):
        trk = "Yes" if it.get("tracked") else "No"
        desc = str(it.get("description", "")).replace("|", "\\|")
        a(f"| `{it['path']}` | {trk} | {it.get('size_bytes', 0):,} | {desc} |")
    ds_readme = REPO_ROOT / "ml-training" / "datasets" / "README.md"
    if ds_readme.exists():
        a(f"| `ml-training/datasets/README.md` | Yes | {ds_readme.stat().st_size:,} | Data-use agreement placeholder README for the restricted E-DAIC datasets directory. |")
    a("")

    a("### 5.2 `ml-training/code/` Folder-by-Folder & File-by-File Reference")
    a("")
    for folder, items in _group_by_folder(code_files, "ml-training/code").items():
        a(f"#### `{folder}`")
        a("")
        a("| File | Tracked | Size (B) | Key Symbols | Description |")
        a("|:---|:---:|---:|:---|:---|")
        for it in items:
            trk = "Yes" if it.get("tracked") else "No"
            syms = ", ".join(f"`{s}`" for s in it.get("key_symbols", [])[:5]) or "—"
            desc = str(it.get("description", "")).replace("|", "\\|")
            a(f"| `{it['path']}` | {trk} | {it.get('size_bytes', 0):,} | {syms} | {desc} |")
        a("")

    a("### 5.3 Tracked Benchmarks (`ml-training/benchmarks/`) & Visualizations (`ml-training/visualizations/`)")
    a("")
    a("| Path | Category | Size (B) | Description |")
    a("|:---|:---|---:|:---|")
    for it in sorted(mt["benchmarks"], key=lambda x: x["path"]):
        desc = str(it.get("description", "")).replace("|", "\\|")
        a(f"| `{it['path']}` | Benchmarks | {it.get('size_bytes', 0):,} | {desc} |")
    for it in sorted(all_viz, key=lambda x: x["path"]):
        cat = it["path"].split("/")[2] if len(it["path"].split("/")) > 2 else "visualizations"
        desc = str(it.get("description", "")).replace("|", "\\|")
        a(f"| `{it['path']}` | Visualizations / {cat} | {it.get('size_bytes', 0):,} | {desc} |")
    a("")

    # Section 6: .gitignored Local Data & Outputs
    a("## 6. Local Data & Output Artifacts Directory Map (`.gitignore`d, Zero PII)")
    a("")
    a("> Directory, file-count, and disk-footprint summary only. Zero participant IDs, clinical PHQ-8 labels, or interview transcript excerpts are exposed.")
    a("")
    a("| Root Folder | File Count | Total Size (MB) | Purpose |")
    a("|:---|---:|---:|:---|")
    gs = mt["gitignored_summaries"]
    for key, label, purpose in [
        ("dataset", "ml-training/dataset/", "Pooled Train/Dev/Test acoustic, DistilBERT, ASR, and Phase 24 feature caches"),
        ("outputs", "ml-training/outputs/", "Historical & Phase 21-24 experiment metrics, predictions, models, and audit logs"),
        ("datasets", "ml-training/datasets/", "Legacy datasets README placeholder"),
        ("edaic-woz", "ml-training/edaic-woz/", "Raw USC E-DAIC corpus release (strictly restricted under data-use agreement)"),
    ]:
        info = gs.get(key, {})
        fc = info.get("file_count", info.get("total_files", 0))
        sz = info.get("total_size_mb", info.get("size_mb", 0.0))
        a(f"| `{label}` | {fc:,} | {sz:,.2f} | {purpose} |")
    a("")

    # Section 7: End-to-End Model-to-Deployment Map
    a("## 7. End-to-End Model-to-Deployment Map (Phases 21–24 → `ml-engine/`)")
    a("")
    a("| Pipeline Stage | Frozen Research Script (`ml-training/code/`) | Exported Artifact (`ml-engine/models/`) | Live `ml-engine/` Target |")
    a("|:---|:---|:---|:---|")
    a("| **Audio Feature Extraction (124-d)** | `raw_audio_parity_v1/extractors.py` & `extract_train_dev.py` | — (stateless DSP: `librosa` MFCC + `openSMILE` eGeMAPS) | `app/services/audio_service.py` -> `/analyze/voice/`, `/fusion/multimodal` |")
    a("| **Participant-Only ASR** | `asr_eval_v1/asr_transcriber.py` | `Systran/faster-whisper-small.en` (CPU `int8`) | `app/services/asr_service.py` -> `/fusion/multimodal` |")
    a("| **DistilBERT Text Encoding** | `text_distilbert_v1/` & `asr_eval_v1/evaluate_distilbert_drift.py` | `distilbert/distilbert-base-uncased` (`W=250, S=190`) | `app/services/text_service.py` -> `/analyze/text/`, `/fusion/multimodal` |")
    a("| **Unimodal Screening Heads** | `export_production_models.py` (Phase 24 `Train+Dev` refit) | `unimodal_audio_combined_124_cls.joblib`, `unimodal_audio_combined_ridge_reg.joblib`, `unimodal_text_whole_median_cls.joblib`, `unimodal_text_whole_mean_std_ridge_reg.joblib` | `/analyze/voice/`, `/analyze/text/`, unimodal fallbacks |")
    a("| **Classification Fusion (`K>=1` / `K>=3`)** | `multimodal_final_test_v1/run_final_test_evaluation.py` | `early_logreg__whole_median.joblib` (`tau=0.2139`), `early_logreg__concat_mean.joblib` (`tau=0.4664`) | `app/services/fusion_service.py` -> `/fusion/multimodal` |")
    a("| **Regression Fusion (Primary & Fallback)** | `multimodal_final_test_v1/run_final_test_evaluation.py` | `early_ridge__audio_combined_124__whole_mean_std.joblib`, `late_convex__audio_combined_ridge__text_whole_mean_std_ridge.joblib` | `app/services/fusion_service.py` -> `/fusion/`, `/fusion/multimodal` |")
    a("")

    out_path = REPO_ROOT / "report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes, {len(lines)} lines)")


if __name__ == "__main__":
    main()
