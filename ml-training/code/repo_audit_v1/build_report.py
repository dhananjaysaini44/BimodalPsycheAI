"""Generate BimodalPsycheAI/report.md from Stage 1 audit JSONs and live directory scans."""
from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
ML_TRAINING_DIR = REPO_ROOT / "ml-training"
AUDIT_DIR = ML_TRAINING_DIR / "outputs" / "repo_audit_v1"

NEW_CODE_FOLDER_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "repo_audit_v1",
        "Pre-Priority 4 Audit",
        "Pre-Priority 4 repository audit, catalog verification, and report generation.",
    ),
    (
        "fusion_visualizations_v1",
        "Phase 23 / Fusion Visualizations",
        "Phase 23 multimodal fusion diagnostic visualization scripts.",
    ),
)


def _inspect_py_file(py_path: Path) -> tuple[list[str], str]:
    """Extract top-level symbols and module docstring summary from a Python file."""
    try:
        source = py_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
    except (OSError, SyntaxError):
        return [], "Python source module."

    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(f"{node.name}()")
        elif isinstance(node, ast.ClassDef):
            symbols.append(node.name)
        if len(symbols) >= 5:
            break

    docstring = ast.get_docstring(tree) or ""
    first_line = docstring.strip().splitlines()[0].strip() if docstring.strip() else ""
    description = first_line or ("Package initialization." if py_path.name == "__init__.py" else "Python source module.")
    return symbols, description


def _augment_new_code_folders(
    code_folders: dict[str, dict],
    ml_training_dir: Path,
    repo_root: Path,
) -> tuple[dict[str, dict], int, int, int]:
    """Scan disk for newly added code subfolders not yet listed in ml_training_catalog.json."""
    augmented = dict(code_folders)
    subfolders_added = 0
    src_added = 0
    test_added = 0

    for folder_name, phase_priority, folder_purpose in NEW_CODE_FOLDER_SPECS:
        if folder_name in augmented:
            continue
        folder_dir = ml_training_dir / "code" / folder_name
        if not folder_dir.is_dir():
            continue
        py_files = sorted(folder_dir.glob("*.py"))
        if not py_files:
            continue

        file_entries: list[dict] = []
        for py_path in py_files:
            symbols, description = _inspect_py_file(py_path)
            file_entries.append(
                {
                    "path": py_path.relative_to(repo_root).as_posix(),
                    "phase_priority": phase_priority,
                    "key_symbols": symbols,
                    "description": description,
                }
            )
            if py_path.name.startswith("test_"):
                test_added += 1
            else:
                src_added += 1

        augmented[folder_name] = {
            "folder_purpose": folder_purpose,
            "files": file_entries,
        }
        subfolders_added += 1

    return augmented, subfolders_added, src_added, test_added


def main() -> None:
    """Build report.md from Stage 1 audit JSONs and dynamic new-folder augmentation."""
    repo_map = json.loads((AUDIT_DIR / "repo_map.json").read_text(encoding="utf-8"))
    ml_cat = json.loads((AUDIT_DIR / "ml_training_catalog.json").read_text(encoding="utf-8"))

    gt = repo_map["git_tracking"]
    df = repo_map["disk_footprint"]
    mods = repo_map["modules"]
    sc = ml_cat["summary_counts"]

    code_folders, subfolders_added, src_added, test_added = _augment_new_code_folders(
        ml_cat["code_folders"],
        ML_TRAINING_DIR,
        REPO_ROOT,
    )

    tracked_files = sc.get("total_tracked_files_in_ml_training", 166)
    source_py_files = sc.get("total_py_source_files_non_test", 109) + src_added
    test_py_files = sc.get("total_test_files", 21) + test_added
    total_py_files = sc.get("total_py_files", source_py_files + test_py_files) + src_added + test_added
    code_subfolders = sc.get("total_code_subfolders", 23) + subfolders_added
    dataset_size_mb = sc.get("total_dataset_size_mb", 2664.70)
    output_size_mb = sc.get("total_output_size_mb", 4541.80)
    notebook_files = len(code_folders.get("notebooks", {}).get("files", [])) or 8

    fusion_vis_dir = ML_TRAINING_DIR / "visualizations" / "fusion"
    fusion_pngs = sorted(fusion_vis_dir.glob("*.png")) if fusion_vis_dir.is_dir() else []

    lines: list[str] = []
    a = lines.append

    a("# BimodalPsycheAI — Repository Architecture, ML Research & Deployment Readiness Report")
    a("")
    a("> **Audit Date**: 2026-12-01 | **Scope**: Full repository (`frontend/`, `backend/`, `ml-engine/`, `ml-training/`, `docs/`, root configs) | **E-DAIC Test Quarantine**: Strict (`N=56` official Test split untouched; zero participant IDs, PHQ-8 scores, or transcript excerpts exposed).")
    a("")

    # Section 1
    a("## 1. Project Overview & Deployment Readiness Summary")
    a("")
    a("**BimodalPsycheAI** is a dual-pathway clinical depression screening platform combining interactive questionnaire screening (PHQ-8) with bimodal voice-first conversational analysis (acoustic prosody/spectral features + participant-only ASR + DistilBERT text representations). Research and model selection on the E-DAIC corpus (`N=163` Train, `N=56` Development, `N=56` quarantined Test) are complete through **Priority 3 (Phase 23)**, establishing frozen unimodal and multimodal fusion baselines ready for **Priority 4 (`ml-engine/` deployment)**.")
    a("")
    a("### Priority Completion Matrix")
    a("")
    a("| Priority / Phase | Scope | Status | Key Outcome |")
    a("|:---|:---|:---|:---|")
    a("| **Phases 1–18C** | Acoustic & text representation research on E-DAIC | Complete | Frozen DistilBERT (`whole__median`, `concat__mean`, `whole__mean_std`, `middle__mean`) selected over SBERT/TF-IDF/trainable attention |")
    a("| **Priority 1 (Phase 21)** | Raw-Audio Feature Parity (`raw_audio_parity_v1/`) | Complete | Live `librosa` MFCC (78-d) + `openSMILE` eGeMAPS (46-d) = 124-d parity verified (`Dev AUC = 0.7008`) |")
    a("| **Priority 2 (Phase 22)** | Participant-Only ASR Evaluation (`asr_eval_v1/`) | Complete | `Systran/faster-whisper-small.en` CPU `int8` (`Mean WER = 0.2191`, `RTF = 0.1027`, `655.2 MB` peak RSS) |")
    a("| **Priority 3 (Phase 23)** | Unimodal Freeze & Multimodal Fusion (`multimodal_fusion_v1/`) | Complete | `early_ridge` (`Dev Ref CCC = 0.4400`, `Dev ASR CCC = 0.5496`); `early_logreg` (`Dev ASR F1 = 0.4800`, `AUC = 0.7302`); `155/155` tests passing |")
    a("| **Pre-Priority 4 Audit** | Repo mapping, `report.md`, `methodology.md` unification | Complete | `report.md` generated; `methodology.md` unified with zero numeric drift |")
    a("| **Priority 4** | Production `ml-engine/` FastAPI inference & Dockerization | **Pending (Next)** | Replace skeleton stubs in `ml-engine/app/routers/` with frozen Phase 21–23 artifacts & align port/contract with `backend/` |")
    a("")
    a("### Immediate Pre-Priority-4 Blockers & Notes")
    a("")
    a("1. **ML-Engine Skeleton Stubs**: `ml-engine/app/routers/text_analysis.py`, `voice_analysis.py`, and `fusion.py` currently return placeholder JSON (`{\"message\": \"... module skeleton\"}`) and do not yet satisfy `backend/`'s `MlAnalysisClient` (`ModelAnalysisResult`) contract.")
    a("2. **Missing Model Artifacts**: `ml-engine/models/` contains only `README.md`; frozen Train-fitted scalers, `Ridge`/`LogisticRegression` weights, Platt calibrators, and thresholds from Phase 23 must be exported into `ml-engine/models/`.")
    a("3. **Port & Docker Alignment**: `backend/` and `frontend/lib/api.ts` default to port `8080`, whereas `docker-compose.yml` maps `5000:5000` for `backend` and references `build: ./backend` and `build: ./ml-engine` without `Dockerfile`s present (and omits `frontend` and `mysql` services).")
    a("")

    # Section 2
    a("## 2. Complete Repository Structure")
    a("")
    gt_counts = gt["tracked_counts_by_top_level"]
    df_top = df["top_level"]
    a(f"- **Git-Tracked Files**: `{gt['total_tracked_files']}` total (`ml-training`: `{gt_counts.get('ml-training', 0)}`, `backend`: `{gt_counts.get('backend', 0)}`, `frontend`: `{gt_counts.get('frontend', 0)}`, `docs`: `{gt_counts.get('docs', 0)}`, `ml-engine`: `{gt_counts.get('ml-engine', 0)}`, root: `{gt_counts.get('root', 0)}`).")
    a(
        f"- **Disk Footprint**: `ml-training/` `{df_top.get('ml-training', {}).get('mb', 0):.2f} MB` "
        f"(dominated by `.gitignored` `edaic-woz/`, `outputs/`, and `dataset/`), "
        f"`frontend/` `{df_top.get('frontend', {}).get('mb', 0):.2f} MB` (`node_modules/` + 21 MP4s in `public/`), "
        f"`.git/` `{df_top.get('.git', {}).get('mb', 0):.2f} MB`, "
        f"`docs/` `{df_top.get('docs', {}).get('mb', 0):.2f} MB`, "
        f"`backend/` `{df_top.get('backend', {}).get('mb', 0):.2f} MB`, "
        f"`ml-engine/` `{df_top.get('ml-engine', {}).get('mb', 0):.2f} MB`."
    )
    a("")
    vis_note = (
        f"Local diagnostic figures (3.50 MB base + {len(fusion_pngs)} fusion/ PNGs)"
        if fusion_pngs
        else "Local diagnostic figures (3.50 MB)"
    )
    a("```text")
    a("BimodalPsycheAI/")
    a("├── .gitignore                     [tracked] Excludes dataset/, edaic-woz/, outputs/, node_modules/, .next/, target/, project.md")
    a("├── README.md                      [tracked] Root project documentation")
    a("├── docker-compose.yml             [tracked] Compose definition (backend:5000, ml-engine:8000; Dockerfiles pending)")
    a("├── report.md                      [new]     This comprehensive repository & ML catalog report")
    a("├── project.md                     [ignored] Local working roadmap & task tracker")
    a("├── docs/                          [tracked] 12 architecture, API, and design documents (5.48 MB)")
    a("├── frontend/                      [tracked] Next.js 16.3.2 / React 19.2.8 / TS 5 UI + 21 MP4s in public/ (323.24 MB)")
    a("│   ├── node_modules/              [ignored] 421.45 MB")
    a("│   └── .next/                     [ignored] 69.30 MB")
    a("├── backend/                       [tracked] Spring Boot 4.1.1 / Java 27 / MySQL 8 REST API & MlAnalysisClient (124 files)")
    a("│   └── target/                    [ignored] 0.52 MB")
    a("├── ml-engine/                     [tracked] FastAPI 0.111.0 inference service skeleton (10 files)")
    a(f"└── ml-training/                   [tracked+ignored] Research & training workspace ({tracked_files} tracked; ~248.2 GB local total)")
    a(f"    ├── code/                      [tracked+new] {code_subfolders} subfolders, {total_py_files} .py files ({source_py_files} src + {test_py_files} tests), {notebook_files} legacy .ipynb")
    a(f"    ├── dataset/                   [ignored] {len(ml_cat['dataset_directories'])} directories, 850 files, {dataset_size_mb:,.2f} MB")
    a(f"    ├── outputs/                   [ignored] {sc.get('total_output_directories', len(ml_cat['output_directories']))} directories, 14,275 files, {output_size_mb:,.2f} MB")
    a("    ├── edaic-woz/                 [ignored] Raw E-DAIC corpus (5,516 files, 246,987.29 MB)")
    a(f"    └── visualizations/            [ignored] {vis_note}")
    a("```")
    a("")

    # Section 3
    a("## 3. Application Services Overview")
    a("")
    for mod_key, label in [
        ("frontend", "Frontend (`frontend/`)"),
        ("backend", "Backend (`backend/`)"),
        ("ml-engine", "ML Engine (`ml-engine/`)"),
    ]:
        m = mods.get(mod_key, {})
        a(f"### {label}")
        a(f"- **Tech Stack**: {', '.join(m.get('tech_stack', []))}")
        a(f"- **Readiness Status**: `{m.get('deployment_readiness', {}).get('status', 'unknown')}`")
        a("- **Key Entry Points**: " + ", ".join(f"`{p}`" for p in m.get("key_entry_points", [])))
        for finding in m.get("deployment_readiness", {}).get("findings", []):
            a(f"  - {finding}")
        a("")

    # Section 4
    a("## 4. Exhaustive `ml-training/` Folder & File Reference")
    a("")
    fusion_summary_part = (
        f", plus **{len(fusion_pngs)}** fusion diagnostic `.png` figures in `visualizations/fusion/`"
        if fusion_pngs
        else ""
    )
    a(
        f"Total cataloged in `ml-training/`: **{tracked_files}** git-tracked files, **{total_py_files}** `.py` files "
        f"(**{source_py_files}** source/package files + **{test_py_files}** test files), **{notebook_files}** `.ipynb` notebooks, "
        f"across **{code_subfolders}** `code/` subfolders and **5** top-level files{fusion_summary_part}."
    )
    a("")
    a("### 4.1 Top-Level `ml-training/` Files")
    a("")
    a("| Path | Tracked | Size (B) | Description |")
    a("|:---|:---:|---:|:---|")
    for rf in ml_cat["root_files"]:
        trk = "Yes" if rf.get("tracked") else "No"
        a(f"| `{rf['path']}` | {trk} | {rf.get('size_bytes', 0)} | {rf['description']} |")
    a("")

    a("### 4.2 `ml-training/code/` Folder-by-Folder & File-by-File Reference")
    a("")
    ordered_folders = [
        "root", "core", "data", "models", "evaluation", "experiments", "audits",
        "scripts", "utils", "visualization", "visualisation",
        "text_baselines_v1", "text_embeddings_v1", "text_embeddings_tuned_v1",
        "text_mlp_v1", "text_segments_v1", "text_distilbert_v1", "text_attention_v1",
        "raw_audio_parity_v1", "asr_eval_v1", "multimodal_fusion_v1",
        "fusion_visualizations_v1", "repo_audit_v1",
        "notebooks", "tests",
    ]
    seen_folders = set()
    for folder in ordered_folders + [k for k in code_folders if k not in ordered_folders]:
        if folder not in code_folders or folder in seen_folders:
            continue
        seen_folders.add(folder)
        info = code_folders[folder]
        display_name = "`ml-training/code/` (root)" if folder == "root" else f"`ml-training/code/{folder}/`"
        a(f"#### {display_name}")
        a(f"*{info['folder_purpose']}*")
        a("")
        a("| File | Phase / Priority | Key Symbols | Description |")
        a("|:---|:---|:---|:---|")
        for fentry in info["files"]:
            syms = ", ".join(f"`{s}`" for s in fentry.get("key_symbols", [])[:5]) or "—"
            desc = fentry["description"].replace("|", "\\|")
            a(f"| `{fentry['path']}` | {fentry['phase_priority']} | {syms} | {desc} |")
        a("")

    # Section 4.3
    a("### 4.3 `ml-training/visualizations/fusion/` (Phase 23 Multimodal Fusion Figures)")
    a("")
    if fusion_pngs:
        total_vis_kb = sum(p.stat().st_size for p in fusion_pngs) / 1024.0
        a(f"Found **{len(fusion_pngs)}** `.png` diagnostic figures (`{total_vis_kb:.1f} KB` total):")
        a("")
        a("| Figure | Size (KB) | Relative Path |")
        a("|:---|---:|:---|")
        for png_path in fusion_pngs:
            size_kb = png_path.stat().st_size / 1024.0
            rel_path = png_path.relative_to(REPO_ROOT).as_posix()
            a(f"| `{png_path.name}` | {size_kb:.1f} | `{rel_path}` |")
    else:
        a("No `.png` figures currently present in `ml-training/visualizations/fusion/`.")
    a("")

    # Section 5
    a("## 5. Local Data & Output Artifacts Directory Map (`.gitignored`, Zero PII)")
    a("")
    a("> Strictly schema-level, file-count, and disk-footprint inventory. No participant IDs, clinical PHQ-8 labels, or interview transcript contents are included.")
    a("")
    a(f"### 5.1 `ml-training/dataset/` ({len(ml_cat['dataset_directories'])} directories, {dataset_size_mb:.2f} MB)")
    a("")
    a("| Directory | Files | Extensions | Size (MB) | Purpose |")
    a("|:---|---:|:---|---:|:---|")
    for d in ml_cat["dataset_directories"]:
        exts = ", ".join(f"`{k}`:{v}" for k, v in d.get("extensions", {}).items()) or "—"
        a(f"| `{d['path']}` | {d['file_count']} | {exts} | {d['total_size_mb']:.2f} | {d['purpose']} |")
    a("")

    a(f"### 5.2 `ml-training/outputs/` ({len(ml_cat['output_directories'])} directories, {output_size_mb:.2f} MB)")
    a("")
    a("Top-level and primary experiment output folders (aggregating nested subfolders where applicable):")
    a("")
    a("| Directory | Files | Extensions | Size (MB) | Purpose |")
    a("|:---|---:|:---|---:|:---|")
    for d in ml_cat["output_directories"]:
        if d["file_count"] == 0 and d["total_size_mb"] == 0 and d["path"] != "ml-training/outputs":
            continue
        exts = ", ".join(f"`{k}`:{v}" for k, v in d.get("extensions", {}).items()) or "—"
        a(f"| `{d['path']}` | {d['file_count']} | {exts} | {d['total_size_mb']:.2f} | {d['purpose']} |")
    a("")

    # Section 6
    a("## 6. End-to-End Model-to-Deployment Map (Priority 4 `ml-engine/` Targets)")
    a("")
    a("| Pipeline Stage | Frozen Research Script (`ml-training/code/`) | Winning Configuration | Priority 4 `ml-engine/` Target |")
    a("|:---|:---|:---|:---|")
    a("| **Audio Feature Extraction** | `raw_audio_parity_v1/extractors.py` & `raw_audio_parity_v1/extract_train_dev.py` | `librosa` MFCC (78-d) + `openSMILE` eGeMAPS (46-d), `mean_std` (`ddof=1`), 16 kHz mono | `ml-engine/app/routers/voice_analysis.py` + `ml-engine/models/audio_extractor.py` |")
    a("| **Participant-Only ASR** | `asr_eval_v1/asr_transcriber.py` | `Systran/faster-whisper-small.en` (`int8` CPU, `vad_filter=True`, `condition_on_previous_text=False`) | `ml-engine/app/routers/voice_analysis.py` (live speech -> transcript) |")
    a("| **Text Representation** | `text_distilbert_v1/` & `asr_eval_v1/evaluate_distilbert_drift.py` | `distilbert/distilbert-base-uncased` (`W=250`, `S=190`, masked mean); `whole__median` / `concat__mean` (cls), `whole__mean_std` (reg) | `ml-engine/app/routers/text_analysis.py` |")
    a("| **Classification Fusion** | `multimodal_fusion_v1/classification_fusion.py` | `early_logreg__whole_median` (full cohort, Dev ASR AUC `0.7178`) & `early_logreg__concat_mean` (`K>=3`, Dev ASR F1 `0.4800`) | `ml-engine/app/routers/fusion.py` + `ml-engine/models/cls_fusion.joblib` |")
    a("| **Regression Fusion** | `multimodal_fusion_v1/regression_fusion.py` | `early_ridge__audio_combined_124__whole_mean_std` (`alpha=0.001`, unclipped; Dev Ref CCC `0.4400`, Dev ASR CCC `0.5496`) | `ml-engine/app/routers/fusion.py` + `ml-engine/models/reg_fusion.joblib` |")
    a("")

    out_path = REPO_ROOT / "report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, {len(lines)} lines)")


if __name__ == "__main__":
    main()
