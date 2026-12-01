# BimodalPsycheAI — Comprehensive Repository, ML Research & Production Deployment Report

> **Audit Date**: 2026-12-01 | **Scope**: Full repository (`frontend/`, `backend/`, `ml-engine/`, `ml-training/`, `docs/`, root configs) | **E-DAIC Governance**: Official Test split (`N=56`) evaluated once in Phase 24 (`test_pids_in_training = 0`); zero participant IDs, individual PHQ-8 scores, or raw transcript excerpts exposed.

## 1. Project Overview & Deployment Readiness Summary

**BimodalPsycheAI** is a dual-pathway clinical depression screening-support platform combining interactive questionnaire screening (PHQ-8) with bimodal voice-first conversational analysis (124-d acoustic MFCC + eGeMAPS, participant-only `faster-whisper-small.en` ASR, frozen `distilbert-base-uncased`, and Phase 24 Early/Late multimodal fusion). Both **Phase 24** (one-time `Train+Dev -> Official Test` evaluation) and **Priority 4** (`ml-engine/` CPU inference deployment) are complete; **Priority 5** (`backend/` <-> `frontend/` full-stack wiring) is intentionally deferred until frontend/backend integration resumes.

### Priority 1–6 Completion Matrix

| Priority / Phase | Scope | Status | Key Outcome |
|:---|:---|:---|:---|
| **Phases 1–18C** | Acoustic & text representation research on E-DAIC | Complete | Frozen DistilBERT (`whole__median`, `concat__mean`, `whole__mean_std`, `middle__mean`) selected over SBERT/TF-IDF/trainable attention |
| **Priority 1 (Phase 21)** | Raw-Audio Feature Parity (`raw_audio_parity_v1/`) | Complete | Live `librosa` MFCC (78-d) + `openSMILE` eGeMAPS (46-d) = 124-d parity verified (`Dev AUC = 0.7008`) |
| **Priority 2 (Phase 22)** | Participant-Only ASR Evaluation (`asr_eval_v1/`) | Complete | `Systran/faster-whisper-small.en` CPU `int8` (`Dev Mean WER = 0.2191`, `RTF = 0.1027`, `655.2 MB` peak RSS) |
| **Priority 3 (Phase 23)** | Unimodal Freeze & Multimodal Fusion (`multimodal_fusion_v1/`) | Complete | `early_ridge` (`Dev Ref CCC = 0.4400`, `Dev ASR CCC = 0.5496`); `early_logreg` (`Dev ASR F1 = 0.4800`, `AUC = 0.7302`) |
| **Phase 24** | One-Time Held-Out Test (`Train+Dev -> Test N=56`) | Complete | `early_logreg__whole_median` Test ASR **F1 = 0.6977, AUC = 0.8552**; `early_logreg__concat_mean` Test Ref **F1 = 0.6667, AUC = 0.8548**; `early_ridge` Test Ref **CCC = 0.5330** (`5.6255` RMSE), Test ASR **CCC = 0.4495**; `late_convex` Test ASR **RMSE = 6.3843** |
| **Priority 4** | `ml-engine/` CPU Inference, Contract & `api_report.md` | Complete | 7 FastAPI routes live (`MlAnalysisClient` strict 4-field DTO parity), 8 `.joblib` models (`reload_diff = 0.0`), `0.3955 s` `/fusion/multimodal` latency, `1,401.68 MB` peak RSS, **6/6** `ml-engine` + **160/160** `ml-training` tests passing |
| **Priority 5** | Full-Stack `backend/` <-> `frontend/` <-> `ml-engine/` Wiring & Docker | **Deferred** | Pending frontend/backend integration; note `.gitignore` should include `ml-engine/models/*.joblib` & `manifest.json`, and `docker-compose.yml` port `5000` vs `8080` alignment |
| **Priority 6** | Production Hardening & Release Packaging | Pending | Follows Priority 5 |

## 2. Complete Repository Structure

- **Git-Tracked Files**: `399` total (`ml-training`: `201`, `backend`: `124`, `frontend`: `48`, `docs`: `12`, `ml-engine`: `10`, root: `4`).
- **Actual Disk Footprints**: `ml-training/` **254,214.43 MB** (21,036 files; dominated by `.gitignored` `edaic-woz/`, `outputs/`, `dataset/`), `frontend/` **814.47 MB** (21,809 files; `node_modules/` + 21 MP4s in `public/`), `.git/` **616.18 MB** (126 files), `docs/` **5.48 MB** (12 files), `backend/` **0.84 MB** (275 files), `ml-engine/` **0.52 MB** (45 files), root files **0.17 MB**.

```text
BimodalPsycheAI/
├── .gitignore                     [tracked] Excludes dataset/, edaic-woz/, outputs/, node_modules/, .next/, target/, project.md
├── README.md                      [tracked] Root project documentation
├── docker-compose.yml             [tracked] Compose definition (backend:5000, ml-engine:8000; Dockerfiles pending Priority 5)
├── report.md                      [tracked] This exhaustive repository, ml-engine/, and ml-training/ catalog
├── report.html                    [tracked] Unified PDF-exportable technical report (Sections 1-27 + 42 inline PNGs)
├── project.md                     [ignored] Local working roadmap & task tracker
├── docs/                          [tracked] 12 architecture, API, and design documents (5.48 MB)
├── frontend/                      [tracked] Next.js 16.3.2 / React 19.2.8 / TS 5 UI + 21 MP4s in public/ (814.47 MB total)
├── backend/                       [tracked] Spring Boot 4.1.1 / Java 27 / MySQL 8 REST API & MlAnalysisClient (0.84 MB)
├── ml-engine/                     [tracked+models] FastAPI CPU inference engine (29 non-cache files, 0.52 MB)
│   ├── api_report.md              [tracked] Endpoint contracts, schemas, pipeline & CPU benchmark reference
│   ├── app/                       [tracked] FastAPI main.py, routers/, services/, schemas/, orchestrator/
│   ├── models/                    [artifacts] 8 Phase 24 .joblib models + manifest.json + tracked README.md
│   └── tests/                     [tracked] test_ml_engine_priority4.py (6/6 passing)
└── ml-training/                   [tracked+ignored] E-DAIC research & training workspace (254,214.43 MB local total)
    ├── code/                      [tracked] 25+ packages/folders, 159+ non-cache files (Phases 1-24 + documentation_v1/)
    ├── benchmarks/                [tracked] 3 summary benchmark CSVs
    ├── visualizations/            [tracked] 42 PNGs across audio/ (7), text/ (16), comparison/ (2), fusion/ (10), deployed/ (7)
    ├── dataset/                   [ignored] 866 files, 2,667.55 MB
    ├── outputs/                   [ignored] 14,316 files, 4,542.81 MB
    └── edaic-woz/                 [ignored] Raw E-DAIC corpus (5,516 files, 246,987.29 MB)
```

## 3. Application Services Overview

### Frontend (`frontend/`)
- **Tech Stack**: Next.js 16.3.2, React 19.2.8, TypeScript 5, Tailwind CSS v4 (`814.47 MB` incl. `node_modules/` and `323.24 MB` across 21 MP4s in `public/`).
- **Readiness**: UI, auth, dashboard, and assessment pages implemented; defaults `NEXT_PUBLIC_API_URL` to `http://localhost:8080` (`Dockerfile` deferred to Priority 5).

### Backend (`backend/`)
- **Tech Stack**: Spring Boot 4.1.1, Java 27, MySQL 8, `MlAnalysisClient` (`JdkClientHttpRequestFactory`, `fail-on-unknown-properties=true`).
- **Readiness**: Full REST API, JWT+OTP auth, AES encryption, audio storage, and `MlAnalysisClient` implemented (`Dockerfile` & port `5000` vs `8080` alignment deferred to Priority 5).

### ML Engine (`ml-engine/`) — Live CPU-Ready (Priority 4 Complete)
- **Tech Stack**: FastAPI `0.123.10`, Uvicorn, `opensmile 2.6.0`, `librosa 0.11.0`, `faster-whisper 1.2.1` (`small.en` `int8`), `transformers 5.17.0` (`distilbert-base-uncased` CPU), `scikit-learn 1.5.2`.
- **Contract & Performance**: See [ml-engine/api_report.md](ml-engine/api_report.md) for all 7 endpoints. Measured on CPU (`bert_device=cpu`, synthetic 10s WAV): startup **`{cpu['startup_load_sec']:.4f} s`**, audio 124-d **`{cpu['audio_extraction_sec']:.4f} s`**, Faster-Whisper ASR **`{cpu['faster_whisper_asr_sec']:.4f} s`**, DistilBERT **`{cpu['distilbert_encoding_sec']:.4f} s`**, end-to-end `/fusion/multimodal` **`{cpu['end_to_end_fusion_with_text_sec']:.4f} s`**, peak RSS **`{cpu['peak_rss_mb']:.2f} MB`**.

## 4. Exhaustive `ml-engine/` Folder & File Reference

Cataloged **29** non-cache files in `ml-engine/` (`0.5196 MB`, excluding `16` `__pycache__` `.pyc` files):

### `ml-engine/ (root)`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/api_report.md` | No | 10,593 | — | Production API contract, endpoint schemas, internal pipeline overview, and CPU benchmark reference for ml-engine/. |
| `ml-engine/requirements.txt` | Yes | 318 | — | Pinned Python dependencies for the CPU-only FastAPI ML Engine (FastAPI, openSMILE, faster-whisper, transformers, scikit-learn). |

### `ml-engine/app/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/app/main.py` | Yes | 1,323 | `def lifespan`, `def health` | FastAPI application entry point configuring lifespan ModelRegistry startup, routers (/orchestrator, /analyze/text, /analyze/voice, /fusion), and /health. |

### `ml-engine/app/orchestrator/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/app/orchestrator/crisis_detector.py` | Yes | 476 | `def check_crisis_signal` | Rule-based crisis keyword screening helper (check_crisis_signal) for conversational orchestrator safety checks. |
| `ml-engine/app/orchestrator/sentiment_scorer.py` | Yes | 405 | `def score_turn_sentiment` | VADER compound sentiment scoring helper (score_turn_sentiment) returning [-1.0, 1.0] polarity for dialogue turns. |

### `ml-engine/app/routers/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/app/routers/fusion.py` | Yes | 3,503 | `def fuse_scores`, `def fuse_multimodal` | FastAPI router exposing /fusion/ (late-convex score fusion) and /fusion/multimodal (full Phase 24 early fusion with ASR and fallbacks). |
| `ml-engine/app/routers/orchestrator.py` | Yes | 821 | `class TextPayload`, `def sentiment_route`, `def crisis_route` | FastAPI router exposing /orchestrator/sentiment and /orchestrator/crisis endpoints for backend dialogue orchestration. |
| `ml-engine/app/routers/text_analysis.py` | Yes | 5,832 | `class TextAnalysisRequest`, `class ModelAnalysisResult`, `def _get_from_registry`, `def _get_fallback_text_encoder`, `def _compute_severity` | FastAPI router exposing /analyze/text/ for unimodal DistilBERT + LinearSVC/Ridge screening returning strict 4-field ModelAnalysisResult. |
| `ml-engine/app/routers/voice_analysis.py` | Yes | 3,529 | `class ModelAnalysisResult`, `def _resolve_audio_models`, `def analyze_voice` | FastAPI router exposing /analyze/voice/ for unimodal 124-d MFCC+eGeMAPS + LinearSVC/Ridge screening returning strict 4-field ModelAnalysisResult. |

### `ml-engine/app/schemas/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/app/schemas/__init__.py` | No | 220 | — | Package exports for Pydantic request/response schemas in ml-engine/app/schemas/. |
| `ml-engine/app/schemas/analysis.py` | No | 2,266 | `def _validate_finite`, `class ModelAnalysisResult(check_finite)`, `class BackendFusionRequest(check_finite)`, `class MultimodalFusionResponse(check_finite)` | Strict Pydantic v2 schemas (ModelAnalysisResult, BackendFusionRequest, MultimodalFusionResponse) with finite-number and extra-field guards. |

### `ml-engine/app/services/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/app/services/__init__.py` | No | 450 | — | Package exports for ml-engine/app/services/. |
| `ml-engine/app/services/asr_service.py` | No | 5,596 | `class ASRResult`, `def load_asr_model`, `def _normalize_for_hallucination_check`, `def _is_boilerplate_hallucination`, `def transcribe_waveform_16k` | CPU Faster-Whisper (small.en, int8) ASR service with VAD filtering and boilerplate hallucination suppression. |
| `ml-engine/app/services/audio_service.py` | No | 10,413 | `def get_smile_egemaps`, `class ValidatedAudio`, `class AudioExtractionResult`, `def validate_and_load_wav_bytes`, `def pool_mean_std` | CPU audio validation, 16 kHz mono resampling, 124-d MFCC + openSMILE eGeMAPS feature extraction, and unimodal voice scoring. |
| `ml-engine/app/services/fusion_service.py` | No | 16,939 | `def _clamp`, `def _score_to_severity`, `def _pool_mean_std`, `def _predict_svc_platt`, `def fuse_late_scores` | End-to-end multimodal fusion orchestration implementing Phase 24 early_ridge, dynamic K>=3 early_logreg, late_convex, and fallback routing. |
| `ml-engine/app/services/model_registry.py` | No | 8,282 | `def _sha256_file`, `class ModelRegistry(__new__, __init__, load_all, _load_manifest_and_joblibs, _load_opensmile, _load_whisper)`, `def get_model_registry` | Thread-safe startup singleton loading all 8 .joblib pipelines with SHA-256 verification, openSMILE, Faster-Whisper, and DistilBERT. |
| `ml-engine/app/services/text_service.py` | No | 9,751 | `class TextFeatureResult`, `def load_text_encoder`, `def extract_participant_text`, `def chunk_transcript`, `def encode_chunks_with_pooling` | Frozen DistilBERT-base-uncased chunked text encoder (W=250, S=190) with masked mean pooling and whole_median/whole_mean_std/concat_mean aggregation. |

### `ml-engine/data/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/data/question_bank.json` | Yes | 1,268 | — | Structured conversational screening question bank organized across 7 clinical themes with light and deep prompts. |

### `ml-engine/models/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/models/README.md` | Yes | 2,032 | — | Documentation of production-frozen Phase 24 .joblib artifacts, SHA-256 checksums, and reproduction CLI command. |
| `ml-engine/models/early_logreg__concat_mean.joblib` | No | 86,890 | `sha256_prefix:43af04798568dcd3`, `feature_dim:2428`, `n_train_dev:211` | Primary long-session multimodal classification pipeline (K >= 3, LogisticRegression on 2,428-d concat_mean features) (SHA-256 prefix 43af04798568dcd3). |
| `ml-engine/models/early_logreg__whole_median.joblib` | No | 33,114 | `sha256_prefix:6f13a15fe80e5d5c`, `feature_dim:892`, `n_train_dev:219` | Primary multimodal classification pipeline (K >= 1, LogisticRegression on 892-d early fusion features) (SHA-256 prefix 6f13a15fe80e5d5c). |
| `ml-engine/models/early_ridge__audio_combined_124__whole_mean_std.joblib` | No | 59,683 | `sha256_prefix:e637c05754e93d57`, `feature_dim:1660`, `n_train_dev:219` | Primary multimodal regression pipeline (Ridge on 1,660-d 124-d audio + 1,536-d whole_mean_std text) (SHA-256 prefix e637c05754e93d57). |
| `ml-engine/models/late_convex__audio_combined_ridge__text_whole_mean_std_ridge.joblib` | No | 54,609 | `sha256_prefix:2cfce52e55fab919`, `feature_dim:n/a`, `n_train_dev:219` | Conservative late-convex regression fallback (0.10 audio + 0.90 text Ridge predictions) (SHA-256 prefix 2cfce52e55fab919). |
| `ml-engine/models/manifest.json` | No | 3,076 | — | Machine-readable manifest containing schema version, train_dev_full_n=219, test_pids_in_training=0, library versions, and model SHA-256/tau metadata. |
| `ml-engine/models/unimodal_audio_combined_124_cls.joblib` | No | 5,832 | `sha256_prefix:1a996fc53985647b`, `feature_dim:124`, `n_train_dev:219` | Unimodal voice classification pipeline (LinearSVC + Platt calibration on 124-d MFCC+eGeMAPS features) (SHA-256 prefix 1a996fc53985647b). |
| `ml-engine/models/unimodal_audio_combined_ridge_reg.joblib` | No | 5,023 | `sha256_prefix:b917eb7abb662895`, `feature_dim:124`, `n_train_dev:219` | Unimodal voice regression pipeline (Ridge on 124-d MFCC+eGeMAPS features) (SHA-256 prefix b917eb7abb662895). |
| `ml-engine/models/unimodal_text_whole_mean_std_ridge_reg.joblib` | No | 50,224 | `sha256_prefix:af76dcc9d2dfc2b9`, `feature_dim:1536`, `n_train_dev:219` | Unimodal text regression pipeline (Ridge on 1,536-d DistilBERT whole_mean_std) (SHA-256 prefix af76dcc9d2dfc2b9). |
| `ml-engine/models/unimodal_text_whole_median_cls.joblib` | No | 26,456 | `sha256_prefix:66a2275cdb1f764d`, `feature_dim:768`, `n_train_dev:219` | Unimodal text classification pipeline (LinearSVC + Platt calibration on 768-d DistilBERT whole_median) (SHA-256 prefix 66a2275cdb1f764d). |

### `ml-engine/tests/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-engine/tests/test_ml_engine_priority4.py` | No | 7,611 | `def _make_wav_bytes`, `def client`, `def test_health_and_orchestrator_preserved`, `def test_phase24_sha256_and_reload_parity`, `def test_ml_analysis_client_strict_4_field_contract` | Pytest suite (6 tests) verifying /health, SHA-256 reload parity, strict 4-field contracts, silent/corrupted audio, K=1/K>=3 routing, and 422 guardrails. |

## 5. Exhaustive `ml-training/` Folder & File Reference

Cataloged **5** top-level files, **162** non-cache files in `ml-training/code/`, **3** benchmark CSVs, and **42** PNGs in `ml-training/visualizations/`.

### 5.1 Top-Level `ml-training/` Files

| File | Tracked | Size (B) | Description |
|:---|:---:|---:|:---|
| `ml-training/BiModelPsycheAI Starting Checklist.md` | Yes | 2,971 | Top-level ml-training documentation/configuration file (BiModelPsycheAI Starting Checklist.md). |
| `ml-training/index.html` | Yes | 84,662 | Top-level ml-training documentation/configuration file (index.html). |
| `ml-training/methodology.md` | Yes | 285,345 | Top-level ml-training documentation/configuration file (methodology.md). |
| `ml-training/model_selection.md` | Yes | 21,317 | Top-level ml-training documentation/configuration file (model_selection.md). |
| `ml-training/requirements.txt` | Yes | 139 | Top-level ml-training documentation/configuration file (requirements.txt). |
| `ml-training/datasets/README.md` | Yes | 477 | Data-use agreement placeholder README for the restricted E-DAIC datasets directory. |

### 5.2 `ml-training/code/` Folder-by-Folder & File-by-File Reference

#### `ml-training/code/ (root)`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/__init__.py` | Yes | 38 | — | BimodalPsycheAI code package. |
| `ml-training/code/config.py` | Yes | 255 | — | Central configuration for the E-DAIC depression-detection benchmark. Re-exported from core.config for seamless backwards-compatibility. |
| `ml-training/code/dataset_generation.py` | Yes | 234 | — | Dataset Generation and Pooling Pipeline for E-DAIC Benchmark. Re-exported from data.dataset_generation for backwards compatibility. |
| `ml-training/code/export_production_models.py` | No | 9,847 | `def _sha256`, `def _tune_threshold_f1`, `def _fit_svc_platt`, `def _load_audio_td`, `def _load_text_td` | Priority 4 (Stage 2): Reproducible Production Model Sync & Unimodal Export CLI. |
| `ml-training/code/feature_extraction.py` | Yes | 184 | — | Feature Extraction Layer for E-DAIC Depression Detection Benchmark. Re-exported from data.feature_extraction for backwards compatibility. |
| `ml-training/code/pooling.py` | Yes | 311 | — | Temporal Pooling Module for E-DAIC Benchmark Representations. Re-exported from data.pooling for backwards compatibility. |
| `ml-training/code/run_repeated_cv.py` | Yes | 309 | — | Repeated Stratified Cross-Validation Benchmark for E-DAIC. Re-exported from experiments.run_repeated_cv for backwards compatibility. |
| `ml-training/code/split_loader.py` | Yes | 161 | — | Split-Aware Dataset Loading Module for E-DAIC Benchmark. Re-exported from data.split_loader for backwards compatibility. |
| `ml-training/code/summarize_models.py` | Yes | 270 | — | Model Performance Summarization Script for E-DAIC Benchmark. Re-exported from scripts.summarize_models for backwards compatibility. |

#### `ml-training/code/asr_eval_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/asr_eval_v1/__init__.py` | Yes | 87 | — | Phase 22: Participant-Only ASR Evaluation & DistilBERT Drift Analysis Package. |
| `ml-training/code/asr_eval_v1/asr_transcriber.py` | Yes | 6,253 | `class SlicedAudioResult`, `def merge_intervals`, `def load_and_slice_participant_audio`, `def compute_wer_cer`, `def transcribe_audio_segment` | Participant-Only Audio Slicing & Faster-Whisper CPU (int8) Transcriber. |
| `ml-training/code/asr_eval_v1/evaluate_distilbert_drift.py` | Yes | 34,826 | `def set_seed`, `def chunk_transcript`, `def encode_chunks_with_pooling`, `def aggregate_mean`, `def aggregate_median` | Phase 22: DistilBERT Reference-vs-ASR Drift Evaluation. |
| `ml-training/code/asr_eval_v1/run_asr_sample_benchmark.py` | Yes | 10,111 | `def select_balanced_dev_sample`, `def check_hallucination_flags`, `def main` | Phase 22 Stage 2: Sequential Small-Sample ASR Benchmarking (Orchestrator Only). |
| `ml-training/code/asr_eval_v1/transcribe_dev_full.py` | Yes | 4,758 | `def main` | Phase 22 Stage 3 (Orchestrator Sequential): Full Development Split (N=56) ASR Transcription. |

#### `ml-training/code/audits/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/audits/__init__.py` | Yes | 0 | — | Training/evaluation Python module __init__.py. |
| `ml-training/code/audits/audit_classical_controlled.py` | Yes | 18,349 | `class AuditResult(__init__, record_pass, record_warning, record_failure)`, `def audit_controlled_benchmark` | Forensic Audit Module for Controlled Classical E-DAIC Benchmark. |
| `ml-training/code/audits/audit_phases1_to_4.py` | Yes | 18,317 | `def run_phase1_inventory`, `def run_phase2_split_integrity`, `def run_phase3_metric_verification`, `def run_phase4_original_cv_stability` | Audit Phases 1-4 for E-DAIC Classification Benchmark. |
| `ml-training/code/audits/audit_regression_forensic.py` | Yes | 20,910 | `def record_check`, `def run_audit` | Independent Forensic Audit Script for E-DAIC Classical Regression Benchmark (Prompt 5B). |
| `ml-training/code/audits/audit_rf_anomaly.py` | Yes | 6,162 | `def audit_random_forest_anomaly` | Investigate the RandomForest Anomaly on Development Split (Phase 7). |

#### `ml-training/code/core/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/core/__init__.py` | Yes | 61 | — | Core package initialization. |
| `ml-training/code/core/config.py` | Yes | 5,987 | `class FeatureSpec`, `def detect_delimiter` | Central configuration for the E-DAIC depression-detection benchmark. Preserves existing project structure and resolves delimiter/path ambiguities. |

#### `ml-training/code/data/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/data/__init__.py` | Yes | 3,283 | — | Data management, feature extraction, pooling, and split loading package. |
| `ml-training/code/data/dataset_generation.py` | Yes | 13,178 | `def load_official_labels_and_splits`, `def validate_dataset_integrity`, `def generate_representation_datasets`, `def generate_all_datasets` | Dataset Generation and Pooling Pipeline for E-DAIC Benchmark. |
| `ml-training/code/data/deep_dataset_builder.py` | Yes | 24,276 | `def process_participant_deep_features`, `def build_all_deep_pooled_datasets` | Stage 0: Deep Feature Master Dataset Generation Module. |
| `ml-training/code/data/feature_extraction.py` | Yes | 15,905 | `class FeatureExtractionError(__init__)`, `class ExtractionResult(summary)`, `def get_feature_path`, `def _save_to_cache`, `def _load_from_cache` | Feature Extraction Layer for E-DAIC Depression Detection Benchmark. |
| `ml-training/code/data/pooling.py` | Yes | 6,344 | `def pool_sequence`, `def compute_all_pooled_variants`, `def get_pooled_feature_names` | Temporal Pooling Module for E-DAIC Benchmark Representations. |
| `ml-training/code/data/split_loader.py` | Yes | 16,399 | `class SplitIntegrityError`, `class OfficialSplits`, `class SplitData(num_participants, num_features, to_dataframe)`, `class DatasetSplits`, `def load_official_splits` | Split-Aware Dataset Loading Module for E-DAIC Benchmark. |
| `ml-training/code/data/temporal_loader.py` | Yes | 9,250 | `def get_participant_sequence`, `def load_temporal_dataset`, `def compute_participant_balanced_scaler`, `class TemporalDataset(__init__, __len__, __getitem__)`, `def pad_collate_fn` | Temporal Sequence Data Loading and Caching Module (E-DAIC Benchmark). |

#### `ml-training/code/documentation_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/documentation_v1/__init__.py` | No | 89 | — | Tracked documentation_v1 package initialization for root report.md and report.html builders. |
| `ml-training/code/documentation_v1/build_report_html.py` | No | 24,062 | — | Builds unified PDF-exportable root report.html combining methodology.md (Sections 1-26), Section 27 Priority 4 summary, KaTeX math, and all 42 inline PNGs. |
| `ml-training/code/documentation_v1/build_report_md.py` | No | 17,999 | — | Generates root report.md cataloging every ml-engine/ and ml-training/ folder, file, disk footprint, and deployment map. |

#### `ml-training/code/evaluation/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/evaluation/__init__.py` | Yes | 47 | — | Evaluation package for E-DAIC benchmark. |
| `ml-training/code/evaluation/classification_evaluator.py` | Yes | 3,213 | `class DevelopmentResult`, `def evaluate_on_development` | Development Evaluation Module for E-DAIC Benchmark. |
| `ml-training/code/evaluation/cross_validation.py` | Yes | 5,296 | `class CrossValidationResult`, `def run_cross_validation` | Training-Only Cross-Validation Module for E-DAIC Benchmark. |
| `ml-training/code/evaluation/regression_evaluator.py` | Yes | 8,869 | `class FoldRegressionResult`, `class CVRegressionResult`, `class DevRegressionResult`, `def run_5fold_cv_regression`, `def run_development_regression` | Regression Evaluation Modules for E-DAIC Benchmark. |

#### `ml-training/code/experiments/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/experiments/__init__.py` | Yes | 48 | — | Experiments package for E-DAIC benchmark. |
| `ml-training/code/experiments/experiment_registry.py` | Yes | 3,038 | `def build_experiment_id`, `def get_completed_experiment_ids`, `def save_experiment_config` | Experiment Registry and Resume State Manager for E-DAIC Benchmark. |
| `ml-training/code/experiments/precache_temporal_data.py` | Yes | 2,009 | `def main` | Pre-caches raw window sequences to .npz for fast sequential loading in Phase 13B. Operates strictly on Train (n=163) and Dev (n=56) splits. Official Test split is strictly quarantined. |
| `ml-training/code/experiments/run_classical_controlled_benchmark.py` | Yes | 38,007 | `def run_controlled_classification`, `def run_controlled_regression`, `def generate_master_comparison_tables`, `def main` | Controlled Classical E-DAIC Benchmark Runner. |
| `ml-training/code/experiments/run_classical_final_test.py` | Yes | 22,572 | `def run_classification_final_test`, `def run_regression_final_test`, `def build_final_release_artifacts`, `def main` | Final Classical Benchmark Release Runner for E-DAIC. |
| `ml-training/code/experiments/run_classification.py` | Yes | 22,567 | `def get_valid_datasets_from_manifest`, `def run_benchmark` | Benchmark Orchestration Module for E-DAIC Classification. |
| `ml-training/code/experiments/run_cnn_embedding_classical_benchmark.py` | Yes | 45,119 | `def compute_sha256`, `def run_stage1_classification`, `def run_stage1_regression`, `def generate_manifest_and_docs`, `def main` | Stage 1: Classical ML Baselines on VGG16 and DenseNet201 Embeddings. |
| `ml-training/code/experiments/run_cnn_embedding_neural_head_benchmark.py` | Yes | 62,624 | `def set_seed`, `def compute_sha256`, `def make_dataloader`, `def train_epoch_classification`, `def eval_classification` | Phase 13A: Neural Prediction Heads on VGG16 and DenseNet201 Embeddings. |
| `ml-training/code/experiments/run_cnn_embedding_temporal_benchmark.py` | Yes | 32,725 | `def calculate_classification_metrics`, `def calculate_regression_metrics`, `def seed_everything`, `def get_device`, `def train_temporal_epoch` | Phase 13B: Temporal Sequence Modeling Benchmark on Deep Audio Embeddings (E-DAIC). |
| `ml-training/code/experiments/run_regression.py` | Yes | 13,352 | `def run_regression_benchmark` | E-DAIC Regression Benchmark Orchestrator (Prompt 5). |
| `ml-training/code/experiments/run_repeated_cv.py` | Yes | 16,336 | `def run_repeated_cv_benchmark`, `def generate_repeated_cv_plots` | Repeated Stratified Cross-Validation (5 Folds x 10 Repeats = 50 Folds) for E-DAIC. |
| `ml-training/code/experiments/run_repeated_cv_regression.py` | Yes | 13,117 | `def run_repeated_cv_regression_benchmark`, `def generate_repeated_cv_regression_plots` | Repeated Cross-Validation (5 Folds x 10 Repeats = 50 Folds) for E-DAIC Regression Benchmark. |

#### `ml-training/code/fusion_visualizations_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/fusion_visualizations_v1/__init__.py` | Yes | 65 | — | Phase 21-23 Fusion Visualization & Unified Portal Package. |
| `ml-training/code/fusion_visualizations_v1/build_unified_index.py` | Yes | 23,987 | `def _extract_css`, `def _extract_original_sections`, `def _row`, `def _build_executive_summary`, `def _build_live_pipeline_section` | Unified Research & Deployment Portal Builder for BimodalPsycheAI. |
| `ml-training/code/fusion_visualizations_v1/generate_fusion_plots.py` | Yes | 49,285 | `def _save_fig`, `def _load_pred_csv`, `def plot_phase21_raw_audio_parity`, `def plot_phase22_asr_benchmark_and_drift`, `def _compute_unimodal_cls_metrics` | Phase 21-23 Multimodal Fusion & Live Pipeline Visualization Suite. Generates 10 publication-grade PNG figures (300 DPI) into: |

#### `ml-training/code/models/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/models/__init__.py` | Yes | 50 | — | Model package for classification benchmark. |
| `ml-training/code/models/classification_models.py` | Yes | 7,521 | `class ModelSpec`, `def _build_dummy`, `def _build_logreg`, `def _build_ridge`, `def _build_linear_svc` | Classifier Registry and Baseline Configurations for E-DAIC Benchmark. |
| `ml-training/code/models/neural_head.py` | Yes | 5,028 | `class MLPHead(__init__, forward)`, `def save_checkpoint`, `def load_checkpoint`, `def predict_with_checkpoint` | Neural Prediction Head for Deep Audio Embeddings (E-DAIC Benchmark). |
| `ml-training/code/models/regression_models.py` | Yes | 6,290 | `class RegressionModelSpec`, `def _build_dummy`, `def _build_linear_regression`, `def _build_ridge`, `def _build_lasso` | Regression Model Registry and Baseline Configurations for E-DAIC Benchmark. |
| `ml-training/code/models/temporal_model.py` | Yes | 7,318 | `class TemporalGRUAttentionModel(__init__, forward)`, `def save_temporal_checkpoint`, `def load_temporal_checkpoint`, `def predict_temporal_sequence` | Temporal Sequence Model for Deep Audio Embeddings (E-DAIC Benchmark). |

#### `ml-training/code/multimodal_final_test_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/multimodal_final_test_v1/__init__.py` | Yes | 100 | — | Phase 24: One-Time Held-Out Test Evaluation (Train+Dev -> Official Test N=56) & Model Export. |
| `ml-training/code/multimodal_final_test_v1/extract_test_asr.py` | Yes | 11,657 | `def main` | Phase 24 (Subagent 1B): Official E-DAIC Test Split (N=56) Participant-Only ASR & DistilBERT Extractor. |
| `ml-training/code/multimodal_final_test_v1/extract_test_audio.py` | Yes | 4,925 | `def _extract_worker`, `def main` | Phase 24: Official E-DAIC Test (N=56) Raw-Audio Feature Extraction. |
| `ml-training/code/multimodal_final_test_v1/generate_deployed_visuals.py` | Yes | 19,109 | `def plot_1_cls_test_comparison`, `def plot_2_cls_roc_pr_curves`, `def plot_3_cls_confusion_matrices`, `def plot_4_reg_test_comparison`, `def plot_5_reg_actual_vs_pred` | Phase 24 Stage 3: Generate Publication-Grade Deployed Model Visuals (300 DPI). |
| `ml-training/code/multimodal_final_test_v1/run_final_test_evaluation.py` | Yes | 32,040 | `def _make_block_scaler`, `def _sha256`, `def _tune_threshold_f1`, `def _cls_bootstrap_ci`, `def _reg_bootstrap_ci` | Phase 24: One-Time, Zero-Leakage Final Evaluation on Official E-DAIC Test Split (N=56). |
| `ml-training/code/multimodal_final_test_v1/update_index_deployed_tab.py` | Yes | 9,601 | `def _build_deployed_section`, `def main` | Phase 24 Stage 3: Add the 'Deployed Models' tab to ml-training/index.html. |

#### `ml-training/code/multimodal_fusion_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/multimodal_fusion_v1/__init__.py` | Yes | 74 | — | Phase 23: Unimodal Freeze & Audio-Text Multimodal Fusion Package. |
| `ml-training/code/multimodal_fusion_v1/classification_fusion.py` | Yes | 32,447 | `def set_global_seed`, `def tune_threshold_f1`, `def stratified_bootstrap_ci`, `def load_aligned_feature_bundle`, `def preprocess_early_blocks` | BimodalPsycheAI Phase 23 - Stage 3A: Classification Fusion Pipeline. |
| `ml-training/code/multimodal_fusion_v1/generate_reports.py` | Yes | 14,163 | `def _paired_bootstrap_cls`, `def _paired_bootstrap_reg`, `def main` | Synchronization Barrier 2: Unified Comparison, Paired Bootstrap Deltas & Fusion Selection Report. |
| `ml-training/code/multimodal_fusion_v1/regression_fusion.py` | Yes | 27,205 | `def set_deterministic_seed`, `def compute_full_metrics`, `def _better_score`, `def load_aligned_data`, `def _scale_concat_blocks` | Multimodal Regression Fusion Pipeline (Phase 23 - Stage 3B). |
| `ml-training/code/multimodal_fusion_v1/unimodal_freeze.py` | Yes | 16,571 | `def calibrate_threshold_oof`, `def load_text_split`, `def run_frozen_classifier`, `def run_frozen_regressor`, `def main` | Phase 23 Stage 2: Unimodal Freeze & Canonical Train OOF / Dev Prediction Generation. |

#### `ml-training/code/notebooks/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/notebooks/Baseline_model- LinearSVC(mean+std+minmax).ipynb` | Yes | 103,799 | — | Supporting file Baseline_model- LinearSVC(mean+std+minmax).ipynb in ml-training/code/. |
| `ml-training/code/notebooks/Baseline_models - LinearSVC(mean).ipynb` | Yes | 154,807 | — | Supporting file Baseline_models - LinearSVC(mean).ipynb in ml-training/code/. |
| `ml-training/code/notebooks/Baseline_models - LinearSVC(mean+std).ipynb` | Yes | 117,404 | — | Supporting file Baseline_models - LinearSVC(mean+std).ipynb in ml-training/code/. |
| `ml-training/code/notebooks/Baseline_models.ipynb` | Yes | 138,578 | — | Supporting file Baseline_models.ipynb in ml-training/code/. |
| `ml-training/code/notebooks/MFCC (mean).ipynb` | Yes | 50,327 | — | Supporting file MFCC (mean).ipynb in ml-training/code/. |
| `ml-training/code/notebooks/MFCC (mean+std).ipynb` | Yes | 49,145 | — | Supporting file MFCC (mean+std).ipynb in ml-training/code/. |
| `ml-training/code/notebooks/MFCC(mean+std+minmax).ipynb` | Yes | 62,957 | — | Supporting file MFCC(mean+std+minmax).ipynb in ml-training/code/. |
| `ml-training/code/notebooks/Validation_data.ipynb` | Yes | 48,993 | — | Supporting file Validation_data.ipynb in ml-training/code/. |

#### `ml-training/code/notebooks/.ipynb_checkpoints/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/notebooks/.ipynb_checkpoints/Baseline_model- LinearSVC(mean+std+minmax)-checkpoint.ipynb` | No | 72 | — | Supporting file Baseline_model- LinearSVC(mean+std+minmax)-checkpoint.ipynb in ml-training/code/. |
| `ml-training/code/notebooks/.ipynb_checkpoints/Baseline_models - LinearSVC(mean)-checkpoint.ipynb` | No | 154,807 | — | Supporting file Baseline_models - LinearSVC(mean)-checkpoint.ipynb in ml-training/code/. |
| `ml-training/code/notebooks/.ipynb_checkpoints/Baseline_models - LinearSVC(mean+std)-checkpoint.ipynb` | No | 117,404 | — | Supporting file Baseline_models - LinearSVC(mean+std)-checkpoint.ipynb in ml-training/code/. |
| `ml-training/code/notebooks/.ipynb_checkpoints/Baseline_models-checkpoint.ipynb` | No | 136,019 | — | Supporting file Baseline_models-checkpoint.ipynb in ml-training/code/. |
| `ml-training/code/notebooks/.ipynb_checkpoints/MFCC (mean)-checkpoint.ipynb` | No | 50,327 | — | Supporting file MFCC (mean)-checkpoint.ipynb in ml-training/code/. |
| `ml-training/code/notebooks/.ipynb_checkpoints/MFCC (mean+std)-checkpoint.ipynb` | No | 49,145 | — | Supporting file MFCC (mean+std)-checkpoint.ipynb in ml-training/code/. |
| `ml-training/code/notebooks/.ipynb_checkpoints/MFCC(mean+std+minmax)-checkpoint.ipynb` | No | 62,957 | — | Supporting file MFCC(mean+std+minmax)-checkpoint.ipynb in ml-training/code/. |
| `ml-training/code/notebooks/.ipynb_checkpoints/Validation_data-checkpoint.ipynb` | No | 47,714 | — | Supporting file Validation_data-checkpoint.ipynb in ml-training/code/. |

#### `ml-training/code/raw_audio_parity_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/raw_audio_parity_v1/__init__.py` | Yes | 83 | — | Phase 21: Raw-Audio Feature Parity & Acoustic Modality Comparison Package. |
| `ml-training/code/raw_audio_parity_v1/extract_train_dev.py` | Yes | 6,287 | `def _extract_worker`, `def main` | Phase 21 Step 3A: Full Train (N=163) and Dev (N=56) Raw-Audio Feature Extraction. |
| `ml-training/code/raw_audio_parity_v1/extractors.py` | Yes | 8,845 | `def get_smile_egemaps`, `class AudioLoadInfo`, `def load_audio_mono_16k`, `def extract_librosa_mfcc_frames`, `def extract_opensmile_egemaps_frames` | Raw-Audio Feature Extractors for Phase 21 (Roadmap Phase B). |
| `ml-training/code/raw_audio_parity_v1/run_modality_comparison.py` | Yes | 15,922 | `def calibrate_threshold_oof`, `def bootstrap_classification_ci`, `def bootstrap_regression_ci`, `def load_train_dev`, `def run_classification` | Phase 21 Step 3B: Controlled Train/Dev Acoustic Modality Comparison Benchmark. |
| `ml-training/code/raw_audio_parity_v1/run_parity_check.py` | Yes | 12,038 | `def select_parity_sample`, `def _process_one_parity`, `def main` | Phase 21 Step 2: Numerical Parity Check Script (Parallelized across 6 CPU workers). |

#### `ml-training/code/repo_audit_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/repo_audit_v1/__init__.py` | Yes | 69 | — | Pre-Priority 4 repository audit and report generation package. |
| `ml-training/code/repo_audit_v1/build_report.py` | Yes | 18,733 | `def _inspect_py_file`, `def _augment_new_code_folders`, `def main` | Generate BimodalPsycheAI/report.md from Stage 1 audit JSONs and live directory scans. |

#### `ml-training/code/scripts/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/scripts/__init__.py` | Yes | 43 | — | Scripts and utility runners package. |
| `ml-training/code/scripts/summarize_models.py` | Yes | 2,890 | `def summarize` | Training/evaluation Python module summarize_models.py. |

#### `ml-training/code/tests/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/tests/__init__.py` | Yes | 0 | — | Training/evaluation Python module __init__.py. |
| `ml-training/code/tests/test_asr_eval_phase22.py` | Yes | 10,518 | `class TestASREvalPhase22(test_merge_intervals_and_participant_only_slicing, test_empty_and_silent_audio_fallback, test_wer_cer_calculation, test_dev_asr_transcripts_quarantine_and_integrity, test_distilbert_shape_parity, test_drift_outputs_quarantine_and_metric_reproduction)` | Phase 22 Unit & Integration Tests: ASR Evaluation & Semantic Drift. |
| `ml-training/code/tests/test_classical_controlled.py` | Yes | 7,407 | `class TestControlledClassicalBenchmark(test_pipeline_structure_and_scaling, test_fold_hygiene_and_leakage, test_concordance_correlation_coefficient_math, test_dataset_input_integrity_and_dimensions)` | Unit Tests for Controlled Classical E-DAIC Benchmark Suite. |
| `ml-training/code/tests/test_classification_smoke.py` | Yes | 4,252 | `class TestClassificationBenchmarkSmoke(setUpClass, test_results_table_integrity, test_participant_isolation_in_predictions, test_diagnostic_figures_and_data_generated)` | Smoke Test for Prompt 4 Classification Benchmark. |
| `ml-training/code/tests/test_cnn_embedding_classical_stage1.py` | Yes | 11,534 | `class TestStage1ClassicalBaselines(setUpClass, test_01_directories_exist, test_02_manifest_and_docs_exist, test_03_classification_models_and_configs, test_04_regression_models_and_configs, test_05_classification_predictions_integrity)` | Unit tests for Stage 1: Classical ML Baselines on VGG16 and DenseNet201 Embeddings. |
| `ml-training/code/tests/test_cnn_embedding_neural_head_stage13a.py` | Yes | 12,932 | `class TestStage13ANeuralPredictionHeads(setUpClass, test_01_directories_exist, test_02_manifest_and_docs_exist, test_03_classification_models_and_configs, test_04_regression_models_and_configs, test_05_classification_predictions_integrity)` | Unit tests for Phase 13A: Neural Prediction Heads on VGG16 and DenseNet201 Embeddings. |
| `ml-training/code/tests/test_cnn_embedding_temporal_stage13b.py` | Yes | 5,891 | `def test_temporal_model_forward_and_shapes`, `def test_participant_balanced_scaler`, `def test_pad_collate_fn`, `def test_official_test_quarantine`, `def test_checkpoint_roundtrip_fidelity` | Regression and validation test suite for Phase 13B: Temporal Sequence Modeling. |
| `ml-training/code/tests/test_deep_features_stage0.py` | Yes | 10,094 | `class TestDeepFeaturesStage0(setUpClass, test_01_numerical_pooling_mean, test_02_numerical_pooling_mean_std, test_03_single_frame_std_is_zero, test_04_master_datasets_exist, test_05_feature_dimensions_and_row_counts)` | Stage 0 Test Suite: Master Pooled VGG16 and DenseNet201 Datasets. |
| `ml-training/code/tests/test_feature_extraction.py` | Yes | 9,079 | `class TestFeatureExtraction(setUpClass, test_raw_egemaps_dimensions_and_schema, test_raw_mfcc_dimensions_and_schema, test_boaw_egemaps_dimensions_and_delimiter_handling, test_boaw_mfcc_dimensions_and_delimiter_handling, test_value_parity_against_direct_source_read)` | Comprehensive Test Suite for E-DAIC Feature Extraction Layer. |
| `ml-training/code/tests/test_multimodal_final_test_phase24.py` | Yes | 4,130 | `def test_phase24_outputs_and_manifest_exist`, `def test_zero_test_pids_in_training_and_exact_test_alignment`, `def test_classification_test_metric_reproduction_and_prob_bounds`, `def test_regression_test_metric_reproduction_and_unclipped`, `def test_joblib_reload_parity_under_1e7` | Phase 24 unit and integrity tests: One-Time Held-Out Test Evaluation & Model Export. |
| `ml-training/code/tests/test_multimodal_fusion_phase23.py` | Yes | 24,249 | `def _collect_json_pid_ints`, `def _assert_no_test_pids_in_dir`, `class TestMultimodalFusionPhase23(setUpClass, test_strict_test_split_quarantine_all_fusion_artifacts, test_canonical_dataset_alignment_order_and_finiteness, test_zero_leakage_cv_folds_match_seed42_stratified_and_kfold, test_concat_mean_missing_segment_alignment_no_imputation, test_classification_frozen_probability_bounds_and_predictions)` | Phase 23 Unit & Integration Tests: Multimodal Fusion (Audio + Text). |
| `ml-training/code/tests/test_pooling_and_dataset.py` | Yes | 7,520 | `class TestPoolingMathematics(setUp, test_hand_calculated_mean, test_hand_calculated_sample_std, test_hand_calculated_min_max, test_hand_calculated_composites, test_compute_all_pooled_variants_consistency)`, `class TestGeneratedDatasetsValidation(test_labels_file_isolation, test_manifest_contains_all_24_combinations, test_spot_check_pooled_values_against_raw_extraction)` | Comprehensive Test Suite for Pooling Logic and Generated Datasets. |
| `ml-training/code/tests/test_raw_audio_parity_phase21.py` | Yes | 6,265 | `class TestRawAudioParityPhase21(test_synthetic_extractor_shapes_and_finiteness, test_mean_std_pooling_ddof1_math, test_extracted_datasets_quarantine_and_dimensions, test_prediction_quarantine_and_metric_reproduction)` | Phase 21 Unit & Integration Tests: Raw-Audio Feature Parity & Modality Comparison. |
| `ml-training/code/tests/test_regression_metrics.py` | Yes | 2,706 | `class TestRegressionMetrics(test_perfect_prediction, test_constant_dummy_prediction, test_hand_calculated_ccc, test_inverse_correlation, test_identical_constants)` | Unit tests for Regression Metrics (CCC, RMSE, MAE, R^2). |
| `ml-training/code/tests/test_split_loader.py` | Yes | 12,076 | `class TestSplitLoader(setUpClass, test_official_splits_counts_and_exclusivity, test_load_split_dataset_participant_integrity, test_load_all_splits_container, test_cv_restricted_strictly_to_train, test_missing_participant_detection)` | Test Suite for Split-Aware Dataset Loading and Cross-Validation Guards. |
| `ml-training/code/tests/test_text_attention_stage18c.py` | Yes | 19,735 | `def repo_paths`, `def test_phase18c_artifacts_exist`, `def test_chunk_embeddings_shape_and_numerical_integrity`, `def test_chronological_ordering_and_monotonic_indices`, `def test_variable_sequence_batching_and_collate` | Unit and Integration Tests for Phase 18C: Lightweight Attention Pooling on Frozen DistilBERT Chunk Embeddings. |
| `ml-training/code/tests/test_text_baselines_finalization.py` | Yes | 6,429 | `def finalized_paths`, `def test_finalized_artifacts_exist`, `def test_participant_alignment_and_quarantine`, `def test_metric_reproduction_accuracy`, `def test_char_tfidf_superiority_on_dev` | Unit and Integration Tests for Phase 17A Finalization. |
| `ml-training/code/tests/test_text_baselines_stage17a.py` | Yes | 6,622 | `def test_text_normalization`, `def test_find_and_process_transcript`, `def test_metadata_join_cardinality_and_isolation`, `def test_pipeline_leakage_free_encapsulation`, `def test_concordance_correlation_coefficient` | Unit and Integration Tests for Phase 17A Text Baselines. |
| `ml-training/code/tests/test_text_distilbert_stage18b.py` | Yes | 13,035 | `def repo_paths`, `def test_phase18b_artifacts_exist`, `def test_distilbert_chunk_embeddings_and_segment_features_shapes`, `def test_participant_alignment_and_cohort_splits`, `def test_official_test_split_quarantine` | Unit and Integration Tests for Phase 18B (DistilBERT Embeddings, Chronological Segmentation, and Robust Aggregation). |
| `ml-training/code/tests/test_text_embeddings_stage17b.py` | Yes | 9,692 | `def repo_paths`, `def test_embedding_arrays_and_metadata`, `def test_chunking_metadata_integrity`, `def test_participant_split_alignment_and_quarantine`, `def test_output_artifacts_exist` | Unit and Integration Tests for Phase 17B (Transformer-Based Text Embeddings). |
| `ml-training/code/tests/test_text_embeddings_tuned_stage17b1.py` | Yes | 8,449 | `def repo_paths`, `def test_tuned_artifacts_exist`, `def test_participant_alignment_and_quarantine`, `def test_classification_metric_reproduction`, `def test_regression_metric_reproduction` | Unit and Integration Tests for Phase 17B.1 (Hyperparameter Tuning and Verification). |
| `ml-training/code/tests/test_text_mlp_stage17c.py` | Yes | 10,643 | `def repo_paths`, `def test_phase17c_artifacts_exist`, `def test_participant_alignment_and_quarantine`, `def test_classification_metrics_reproduction`, `def test_regression_metrics_reproduction` | Unit and Integration Tests for Phase 17C (Lightweight Deep Learning Prediction Heads). |
| `ml-training/code/tests/test_text_segments_stage18a.py` | Yes | 14,889 | `def repo_paths`, `def test_phase18a_artifacts_exist`, `def test_chunk_embeddings_and_segment_features_shapes`, `def test_participant_alignment_and_quarantine`, `def test_classification_metrics_reproduction` | Unit and Integration Tests for Phase 18A (Segment-Level MiniLM Embeddings and Robust Aggregation). |

#### `ml-training/code/text_attention_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/text_attention_v1/dataset.py` | Yes | 4,738 | `class ParticipantSequenceDataset(__init__, __len__, __getitem__)`, `def collate_variable_sequences`, `def load_participant_chunk_sequences`, `def load_targets` | Dataset loading and batch collation for Phase 18C. |
| `ml-training/code/text_attention_v1/generate_remaining_plots.py` | Yes | 5,406 | `def main` | Generates remaining diagnostic plots for Phase 18C: 5. paired_bootstrap_differences_attention.png |
| `ml-training/code/text_attention_v1/models.py` | Yes | 3,925 | `class AdditiveAttentionPooling(__init__, forward)`, `class AttentionClassifier(__init__, forward)`, `class AttentionRegressor(__init__, forward)` | Neural Attention Pooling Models for Phase 18C. |
| `ml-training/code/text_attention_v1/plots.py` | Yes | 12,600 | `def plot_classification_benchmark`, `def plot_regression_benchmark`, `def plot_cv_fold_variability`, `def plot_seed_stability`, `def plot_paired_bootstrap_differences` | Diagnostic Plotting Module for Phase 18C. |
| `ml-training/code/text_attention_v1/run_experiments.py` | Yes | 44,898 | `def set_seed`, `def compute_ccc`, `def bootstrap_ci`, `def calibrate_threshold`, `def train_fold` | Phase 18C Experiment Runner: Trainable Attention Pooling on Frozen DistilBERT Embeddings. |

#### `ml-training/code/text_baselines_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/text_baselines_v1/__init__.py` | Yes | 308 | — | Text Baselines Module (Phase 17A) for BimodalPsycheAI. |
| `ml-training/code/text_baselines_v1/finalize_text_baselines.py` | Yes | 34,138 | `def get_feature_extractor`, `def concordance_correlation_coefficient`, `def run_classification_finalization`, `def run_regression_finalization`, `def compile_final_report` | Phase 17A Finalization: Calibrated Classical Text Baselines. |
| `ml-training/code/text_baselines_v1/run_forensic_audit.py` | Yes | 56,985 | `def concordance_correlation_coefficient`, `def audit_data_integrity`, `def audit_metric_reproduction`, `def run_diagnostic_and_corrective_experiments`, `def run_full_audit` | Forensic Audit and Failure Diagnosis Script for Phase 17A Text Baselines. |
| `ml-training/code/text_baselines_v1/run_phase_17a.py` | Yes | 15,545 | `def generate_classification_summary_md`, `def generate_regression_summary_md`, `def generate_all_markdown_reports`, `def main` | Master Orchestration Script for Phase 17A: Text Baselines and Transcript Integration. |
| `ml-training/code/text_baselines_v1/text_evaluator.py` | Yes | 22,324 | `def evaluate_classification_cv`, `def evaluate_classification_dev`, `def evaluate_regression_cv`, `def evaluate_regression_dev`, `def run_all_text_baselines` | Text Baselines Evaluator for Phase 17A. |
| `ml-training/code/text_baselines_v1/text_pipeline.py` | Yes | 4,087 | `def build_feature_extractor`, `def build_classification_pipeline`, `def build_regression_pipeline` | Text Feature Extraction and Classical ML Pipeline Definitions for Phase 17A. |
| `ml-training/code/text_baselines_v1/transcript_eda.py` | Yes | 15,877 | `def compute_distribution_metrics`, `def analyze_length_distributions`, `def analyze_target_correlations`, `def analyze_vocabulary`, `def run_transcript_eda` | Transcript Exploratory Data Analysis (EDA) Module for Phase 17A. |
| `ml-training/code/text_baselines_v1/transcript_processor.py` | Yes | 17,754 | `def normalize_text`, `class ParticipantTranscriptRecord`, `def find_transcript_file`, `def process_single_transcript`, `def load_all_official_labels` | Transcript Ingestion, Quality Assurance, and Processing Module for Phase 17A. |

#### `ml-training/code/text_distilbert_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/text_distilbert_v1/extract_chunk_embeddings.py` | Yes | 8,802 | `def set_seed`, `def chunk_transcript`, `def encode_chunks_with_pooling`, `def run_chunk_extraction` | Phase 18B: Extract and Serialize Chunk-Level DistilBERT Embeddings. |
| `ml-training/code/text_distilbert_v1/run_experiments.py` | Yes | 51,640 | `def set_seed`, `def concordance_correlation_coefficient`, `def compute_classification_metrics`, `def compute_regression_metrics`, `def bootstrap_ci` | Phase 18B: Comprehensive Benchmarking Script for DistilBERT Segment-Level Representations. |
| `ml-training/code/text_distilbert_v1/segment_dataset.py` | Yes | 12,421 | `def aggregate_mean`, `def aggregate_median`, `def aggregate_trimmed_mean`, `def aggregate_mean_std`, `def build_segment_assignments` | Phase 18B: DistilBERT Segment Definition, Robust Aggregation, and Representation Generation. |
| `ml-training/code/text_distilbert_v1/smoke_test.py` | Yes | 5,992 | `def run_smoke_test` | Phase 18B: DistilBERT Extraction Smoke Test. |

#### `ml-training/code/text_embeddings_tuned_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/text_embeddings_tuned_v1/__init__.py` | Yes | 92 | — | Phase 17B.1: Hyperparameter Tuning and Verification for Transformer Text Baselines. |
| `ml-training/code/text_embeddings_tuned_v1/tune_embeddings.py` | Yes | 58,441 | `def concordance_correlation_coefficient`, `def compute_regression_metrics`, `def compute_classification_metrics`, `def bootstrap_ci`, `def load_dataset` | Phase 17B.1: Controlled Hyperparameter Tuning and Verification for Transformer Text Baselines. |

#### `ml-training/code/text_embeddings_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/text_embeddings_v1/__init__.py` | Yes | 60 | — | Phase 17B: Transformer-Based Text Embeddings Package. |
| `ml-training/code/text_embeddings_v1/evaluate_embeddings.py` | Yes | 38,658 | `def concordance_correlation_coefficient`, `def compute_regression_metrics`, `def compute_classification_metrics`, `def df_to_markdown`, `def run_classification_benchmark` | Phase 17B: Classical Prediction Heads on Transformer-Based Text Embeddings. |
| `ml-training/code/text_embeddings_v1/extract_embeddings.py` | Yes | 13,098 | `def set_seed`, `def chunk_transcript`, `def extract_embeddings_for_split`, `def run_extraction` | Phase 17B: Extract Transformer Text Embeddings using all-MiniLM-L6-v2. |

#### `ml-training/code/text_mlp_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/text_mlp_v1/__init__.py` | Yes | 79 | — | Phase 17C: Lightweight Deep Learning on Frozen Transformer Embeddings. |
| `ml-training/code/text_mlp_v1/mlp_model.py` | Yes | 4,119 | `class TextMLPHead(__init__, forward)`, `def save_checkpoint`, `def load_checkpoint` | MLP Prediction Head Architecture for Phase 17C. |
| `ml-training/code/text_mlp_v1/run_experiments.py` | Yes | 48,976 | `def load_data`, `def run_cv_experiment`, `def run_initial_baselines`, `def run_hyperparameter_tuning`, `def generate_plots` | Phase 17C: Comprehensive Execution Script for Lightweight Deep Learning Experiments. |
| `ml-training/code/text_mlp_v1/train_eval.py` | Yes | 10,734 | `def set_seed`, `def concordance_correlation_coefficient`, `def compute_regression_metrics`, `def compute_classification_metrics`, `def bootstrap_ci` | Training and Evaluation Engine for Phase 17C Text MLP Models. |

#### `ml-training/code/text_segments_v1/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/text_segments_v1/extract_chunk_embeddings.py` | Yes | 7,707 | `def set_seed`, `def chunk_transcript`, `def run_chunk_extraction` | Phase 18A: Extract and Serialize Chunk-Level MiniLM Embeddings. |
| `ml-training/code/text_segments_v1/run_experiments.py` | Yes | 49,439 | `def set_seed`, `def concordance_correlation_coefficient`, `def compute_classification_metrics`, `def compute_regression_metrics`, `def bootstrap_ci` | Phase 18A: Comprehensive Benchmarking Script for Segment-Level MiniLM Representations. |
| `ml-training/code/text_segments_v1/segment_dataset.py` | Yes | 12,302 | `def aggregate_mean`, `def aggregate_median`, `def aggregate_trimmed_mean`, `def aggregate_mean_std`, `def build_segment_assignments` | Phase 18A: Segment Definition, Robust Aggregation, and Representation Generation. |

#### `ml-training/code/utils/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/utils/__init__.py` | Yes | 54 | — | Utility package for metrics and shared helpers. |
| `ml-training/code/utils/metrics.py` | Yes | 8,694 | `class ClassificationMetrics(to_dict)`, `def compute_classification_metrics`, `def compute_roc_curve_data`, `def compute_pr_curve_data`, `def concordance_correlation_coefficient` | Shared Classification Metrics Utilities for E-DAIC Benchmark. |

#### `ml-training/code/visualisation/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/visualisation/01_build_inventory_and_registry.py` | Yes | 46,823 | `def compute_ccc`, `def scan_artifacts`, `def scan_datasets`, `def build_model_registry`, `def main` | Phase 15 - Script 01: Build Artifact Inventory, Model Registry, and Data Coverage Report. |
| `ml-training/code/visualisation/02_dataset_eda.py` | Yes | 17,314 | `def analyze_targets_and_splits`, `def analyze_feature_dimensions`, `def dedicated_mean_vs_mean_std_analysis`, `def main` | Phase 15 - Script 02: Dataset EDA and Dedicated Mean vs. Mean+Std Analysis. |
| `ml-training/code/visualisation/03_feature_analysis.py` | Yes | 10,960 | `def load_train_features_and_targets`, `def compute_feature_correlations`, `def compute_feature_target_associations`, `def main` | Phase 15 - Script 03: Feature Correlation and Feature-Target Association Analysis. |
| `ml-training/code/visualisation/04_classification_visualizer.py` | Yes | 30,595 | `def load_prediction_data`, `def plot_confusion_matrix`, `def plot_roc_curve`, `def plot_pr_curve`, `def plot_score_distribution` | Phase 15 - Script 04: Classification Model Visualizer and Benchmark Comparisons. |
| `ml-training/code/visualisation/05_regression_visualizer.py` | Yes | 24,118 | `def compute_ccc`, `def get_tier`, `def load_regression_data`, `def plot_actual_vs_predicted`, `def plot_residuals` | Phase 15 - Script 05: Regression Model Visualizer and Benchmark Comparisons. |
| `ml-training/code/visualisation/06_training_diagnostics.py` | Yes | 9,653 | `def plot_neural_head_history`, `def plot_temporal_history`, `def main` | Phase 15 - Script 06: Training Diagnostics and Overfitting Analysis. |
| `ml-training/code/visualisation/07_prediction_correlations.py` | Yes | 9,198 | `def load_dev_participants`, `def select_representative_models`, `def analyze_classification_correlations`, `def analyze_regression_correlations`, `def main` | Phase 15 - Script 07: Prediction and Error Correlation Analysis. |
| `ml-training/code/visualisation/08_generate_dashboard_and_reports.py` | Yes | 43,898 | `def generate_interactive_classification_bubble`, `def generate_interactive_regression_scatter`, `def generate_interactive_phq_distribution`, `def build_visualization_manifest`, `def generate_html_dashboard` | Phase 15 - Script 08: Interactive Dashboards, Manifests, and Comprehensive Reports. |
| `ml-training/code/visualisation/09_interactive_and_publication_heatmaps.py` | Yes | 27,376 | `def load_train_participants`, `def load_all_participants_by_split`, `def save_heatmap_pair`, `def analyze_feature_representation_correlations`, `def analyze_mean_vs_std_block_correlations` | Phase 15 - Script 09: Comprehensive Publication-Quality and Interactive Heatmap Suite. |
| `ml-training/code/visualisation/10_audit_discrepancy_scanner.py` | Yes | 40,791 | `def compute_ccc`, `def build_source_of_truth_map`, `def scan_discrepancies`, `def generate_audit_reports`, `def main` | Phase 15 - Script 10: Exhaustive Discrepancy Scanner and Source-of-Truth Auditor. |
| `ml-training/code/visualisation/__init__.py` | Yes | 994 | — | Phase 15: Comprehensive Model Visualization, Benchmark Comparison, and Dataset EDA. |
| `ml-training/code/visualisation/generate_targeted_cards.py` | Yes | 1,305 | — | Helper script to generate all individual figures, 4-panel visual cards, and markdown cards for targeted audited models (Phase 12 CNN Classical Baselines & Controlled Classical Dummy). |
| `ml-training/code/visualisation/verify_final_audit.py` | Yes | 2,554 | — | Training/evaluation Python module verify_final_audit.py. |

#### `ml-training/code/visualization/`

| File | Tracked | Size (B) | Key Symbols | Description |
|:---|:---:|---:|:---|:---|
| `ml-training/code/visualization/__init__.py` | Yes | 50 | — | Visualization package for E-DAIC benchmark. |
| `ml-training/code/visualization/classification_plots.py` | Yes | 7,568 | `def plot_roc_curve`, `def plot_pr_curve`, `def plot_confusion_matrix`, `def plot_model_comparison`, `def plot_model_pooling_heatmap` | Diagnostic Plotting Module for E-DAIC Classification Benchmark. |
| `ml-training/code/visualization/generate_phase20_visualizations.py` | Yes | 37,128 | `def save_fig`, `def generate_text_classification_plots`, `def generate_text_regression_plots`, `def generate_audio_plots`, `def generate_cross_modality_plots` | Phase 20: Unified Visualization & Benchmark Generation Pipeline. Generates all publication-grade PNG figures for: |
| `ml-training/code/visualization/regression_plots.py` | Yes | 10,373 | `def plot_predicted_vs_actual`, `def plot_residuals`, `def generate_regression_comparison_plots` | Visualization Utilities for E-DAIC Regression Benchmark. |

### 5.3 Tracked Benchmarks (`ml-training/benchmarks/`) & Visualizations (`ml-training/visualizations/`)

| Path | Category | Size (B) | Description |
|:---|:---|---:|:---|
| `ml-training/benchmarks/classification_benchmark.csv` | Benchmarks | 4,586 | Curated benchmark CSV (classification_benchmark.csv) summarizing E-DAIC model evaluation metrics. |
| `ml-training/benchmarks/curated_model_comparison.csv` | Benchmarks | 8,670 | Curated benchmark CSV (curated_model_comparison.csv) summarizing E-DAIC model evaluation metrics. |
| `ml-training/benchmarks/regression_benchmark.csv` | Benchmarks | 4,397 | Curated benchmark CSV (regression_benchmark.csv) summarizing E-DAIC model evaluation metrics. |
| `ml-training/visualizations/audio/audio_classification_confusion_matrices.png` | Visualizations / audio | 82,025 | Publication/report visualization PNG (audio_classification_confusion_matrices.png) in audio/. |
| `ml-training/visualizations/audio/audio_classification_f1_comparison.png` | Visualizations / audio | 118,340 | Publication/report visualization PNG (audio_classification_f1_comparison.png) in audio/. |
| `ml-training/visualizations/audio/audio_classification_roc_auc_comparison.png` | Visualizations / audio | 131,364 | Publication/report visualization PNG (audio_classification_roc_auc_comparison.png) in audio/. |
| `ml-training/visualizations/audio/audio_feature_comparison.png` | Visualizations / audio | 137,136 | Publication/report visualization PNG (audio_feature_comparison.png) in audio/. |
| `ml-training/visualizations/audio/audio_regression_actual_vs_predicted.png` | Visualizations / audio | 234,707 | Publication/report visualization PNG (audio_regression_actual_vs_predicted.png) in audio/. |
| `ml-training/visualizations/audio/audio_regression_ccc_comparison.png` | Visualizations / audio | 139,761 | Publication/report visualization PNG (audio_regression_ccc_comparison.png) in audio/. |
| `ml-training/visualizations/audio/audio_regression_rmse_comparison.png` | Visualizations / audio | 123,551 | Publication/report visualization PNG (audio_regression_rmse_comparison.png) in audio/. |
| `ml-training/visualizations/comparison/audio_vs_text_classification_comparison.png` | Visualizations / comparison | 76,804 | Publication/report visualization PNG (audio_vs_text_classification_comparison.png) in comparison/. |
| `ml-training/visualizations/comparison/audio_vs_text_regression_comparison.png` | Visualizations / comparison | 77,034 | Publication/report visualization PNG (audio_vs_text_regression_comparison.png) in comparison/. |
| `ml-training/visualizations/deployed/deployed_classification_confusion_matrices.png` | Visualizations / deployed | 142,458 | Publication/report visualization PNG (deployed_classification_confusion_matrices.png) in deployed/. |
| `ml-training/visualizations/deployed/deployed_classification_roc_pr_curves.png` | Visualizations / deployed | 613,357 | Publication/report visualization PNG (deployed_classification_roc_pr_curves.png) in deployed/. |
| `ml-training/visualizations/deployed/deployed_classification_test_comparison.png` | Visualizations / deployed | 292,818 | Publication/report visualization PNG (deployed_classification_test_comparison.png) in deployed/. |
| `ml-training/visualizations/deployed/deployed_dev_vs_test_generalization.png` | Visualizations / deployed | 345,450 | Publication/report visualization PNG (deployed_dev_vs_test_generalization.png) in deployed/. |
| `ml-training/visualizations/deployed/deployed_regression_actual_vs_predicted.png` | Visualizations / deployed | 720,393 | Publication/report visualization PNG (deployed_regression_actual_vs_predicted.png) in deployed/. |
| `ml-training/visualizations/deployed/deployed_regression_residuals.png` | Visualizations / deployed | 431,313 | Publication/report visualization PNG (deployed_regression_residuals.png) in deployed/. |
| `ml-training/visualizations/deployed/deployed_regression_test_comparison.png` | Visualizations / deployed | 207,324 | Publication/report visualization PNG (deployed_regression_test_comparison.png) in deployed/. |
| `ml-training/visualizations/fusion/end_to_end_modality_progression.png` | Visualizations / fusion | 695,343 | Publication/report visualization PNG (end_to_end_modality_progression.png) in fusion/. |
| `ml-training/visualizations/fusion/phase21_raw_audio_parity_comparison.png` | Visualizations / fusion | 337,889 | Publication/report visualization PNG (phase21_raw_audio_parity_comparison.png) in fusion/. |
| `ml-training/visualizations/fusion/phase22_asr_benchmark_and_drift.png` | Visualizations / fusion | 383,711 | Publication/report visualization PNG (phase22_asr_benchmark_and_drift.png) in fusion/. |
| `ml-training/visualizations/fusion/phase23_classification_confusion_matrices.png` | Visualizations / fusion | 329,347 | Publication/report visualization PNG (phase23_classification_confusion_matrices.png) in fusion/. |
| `ml-training/visualizations/fusion/phase23_classification_fusion_comparison.png` | Visualizations / fusion | 555,030 | Publication/report visualization PNG (phase23_classification_fusion_comparison.png) in fusion/. |
| `ml-training/visualizations/fusion/phase23_classification_roc_pr_curves.png` | Visualizations / fusion | 871,644 | Publication/report visualization PNG (phase23_classification_roc_pr_curves.png) in fusion/. |
| `ml-training/visualizations/fusion/phase23_paired_bootstrap_deltas.png` | Visualizations / fusion | 607,738 | Publication/report visualization PNG (phase23_paired_bootstrap_deltas.png) in fusion/. |
| `ml-training/visualizations/fusion/phase23_regression_actual_vs_predicted.png` | Visualizations / fusion | 874,182 | Publication/report visualization PNG (phase23_regression_actual_vs_predicted.png) in fusion/. |
| `ml-training/visualizations/fusion/phase23_regression_fusion_comparison.png` | Visualizations / fusion | 450,887 | Publication/report visualization PNG (phase23_regression_fusion_comparison.png) in fusion/. |
| `ml-training/visualizations/fusion/phase23_regression_residuals.png` | Visualizations / fusion | 352,118 | Publication/report visualization PNG (phase23_regression_residuals.png) in fusion/. |
| `ml-training/visualizations/text/text_attention_regression_diagnostics.png` | Visualizations / text | 168,871 | Publication/report visualization PNG (text_attention_regression_diagnostics.png) in text/. |
| `ml-training/visualizations/text/text_attention_seed_stability.png` | Visualizations / text | 69,785 | Publication/report visualization PNG (text_attention_seed_stability.png) in text/. |
| `ml-training/visualizations/text/text_classification_auc_comparison.png` | Visualizations / text | 131,029 | Publication/report visualization PNG (text_classification_auc_comparison.png) in text/. |
| `ml-training/visualizations/text/text_classification_balanced_accuracy.png` | Visualizations / text | 175,407 | Publication/report visualization PNG (text_classification_balanced_accuracy.png) in text/. |
| `ml-training/visualizations/text/text_classification_confusion_matrices.png` | Visualizations / text | 89,285 | Publication/report visualization PNG (text_classification_confusion_matrices.png) in text/. |
| `ml-training/visualizations/text/text_classification_f1_comparison.png` | Visualizations / text | 155,552 | Publication/report visualization PNG (text_classification_f1_comparison.png) in text/. |
| `ml-training/visualizations/text/text_classification_pr_auc_comparison.png` | Visualizations / text | 163,378 | Publication/report visualization PNG (text_classification_pr_auc_comparison.png) in text/. |
| `ml-training/visualizations/text/text_classification_precision_recall_curves.png` | Visualizations / text | 132,384 | Publication/report visualization PNG (text_classification_precision_recall_curves.png) in text/. |
| `ml-training/visualizations/text/text_classification_roc_curves.png` | Visualizations / text | 134,604 | Publication/report visualization PNG (text_classification_roc_curves.png) in text/. |
| `ml-training/visualizations/text/text_pipeline_progression.png` | Visualizations / text | 203,110 | Publication/report visualization PNG (text_pipeline_progression.png) in text/. |
| `ml-training/visualizations/text/text_regression_actual_vs_predicted.png` | Visualizations / text | 235,933 | Publication/report visualization PNG (text_regression_actual_vs_predicted.png) in text/. |
| `ml-training/visualizations/text/text_regression_ccc_comparison.png` | Visualizations / text | 175,408 | Publication/report visualization PNG (text_regression_ccc_comparison.png) in text/. |
| `ml-training/visualizations/text/text_regression_mae_comparison.png` | Visualizations / text | 171,060 | Publication/report visualization PNG (text_regression_mae_comparison.png) in text/. |
| `ml-training/visualizations/text/text_regression_r2_comparison.png` | Visualizations / text | 172,058 | Publication/report visualization PNG (text_regression_r2_comparison.png) in text/. |
| `ml-training/visualizations/text/text_regression_residuals.png` | Visualizations / text | 191,814 | Publication/report visualization PNG (text_regression_residuals.png) in text/. |
| `ml-training/visualizations/text/text_regression_rmse_comparison.png` | Visualizations / text | 181,708 | Publication/report visualization PNG (text_regression_rmse_comparison.png) in text/. |

## 6. Local Data & Output Artifacts Directory Map (`.gitignore`d, Zero PII)

> Directory, file-count, and disk-footprint summary only. Zero participant IDs, clinical PHQ-8 labels, or interview transcript excerpts are exposed.

| Root Folder | File Count | Total Size (MB) | Purpose |
|:---|---:|---:|:---|
| `ml-training/dataset/` | 866 | 0.00 | Pooled Train/Dev/Test acoustic, DistilBERT, ASR, and Phase 24 feature caches |
| `ml-training/outputs/` | 14,317 | 0.00 | Historical & Phase 21-24 experiment metrics, predictions, models, and audit logs |
| `ml-training/datasets/` | 1 | 0.00 | Legacy datasets README placeholder |
| `ml-training/edaic-woz/` | 5,516 | 0.00 | Raw USC E-DAIC corpus release (strictly restricted under data-use agreement) |

## 7. End-to-End Model-to-Deployment Map (Phases 21–24 → `ml-engine/`)

| Pipeline Stage | Frozen Research Script (`ml-training/code/`) | Exported Artifact (`ml-engine/models/`) | Live `ml-engine/` Target |
|:---|:---|:---|:---|
| **Audio Feature Extraction (124-d)** | `raw_audio_parity_v1/extractors.py` & `extract_train_dev.py` | — (stateless DSP: `librosa` MFCC + `openSMILE` eGeMAPS) | `app/services/audio_service.py` -> `/analyze/voice/`, `/fusion/multimodal` |
| **Participant-Only ASR** | `asr_eval_v1/asr_transcriber.py` | `Systran/faster-whisper-small.en` (CPU `int8`) | `app/services/asr_service.py` -> `/fusion/multimodal` |
| **DistilBERT Text Encoding** | `text_distilbert_v1/` & `asr_eval_v1/evaluate_distilbert_drift.py` | `distilbert/distilbert-base-uncased` (`W=250, S=190`) | `app/services/text_service.py` -> `/analyze/text/`, `/fusion/multimodal` |
| **Unimodal Screening Heads** | `export_production_models.py` (Phase 24 `Train+Dev` refit) | `unimodal_audio_combined_124_cls.joblib`, `unimodal_audio_combined_ridge_reg.joblib`, `unimodal_text_whole_median_cls.joblib`, `unimodal_text_whole_mean_std_ridge_reg.joblib` | `/analyze/voice/`, `/analyze/text/`, unimodal fallbacks |
| **Classification Fusion (`K>=1` / `K>=3`)** | `multimodal_final_test_v1/run_final_test_evaluation.py` | `early_logreg__whole_median.joblib` (`tau=0.2139`), `early_logreg__concat_mean.joblib` (`tau=0.4664`) | `app/services/fusion_service.py` -> `/fusion/multimodal` |
| **Regression Fusion (Primary & Fallback)** | `multimodal_final_test_v1/run_final_test_evaluation.py` | `early_ridge__audio_combined_124__whole_mean_std.joblib`, `late_convex__audio_combined_ridge__text_whole_mean_std_ridge.joblib` | `app/services/fusion_service.py` -> `/fusion/`, `/fusion/multimodal` |

