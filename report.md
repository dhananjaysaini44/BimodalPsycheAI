# BimodalPsycheAI — Repository Architecture, ML Research & Deployment Readiness Report

> **Audit Date**: 2026-12-01 | **Scope**: Full repository (`frontend/`, `backend/`, `ml-engine/`, `ml-training/`, `docs/`, root configs) | **E-DAIC Test Quarantine**: Strict (`N=56` official Test split untouched; zero participant IDs, PHQ-8 scores, or transcript excerpts exposed).

## 1. Project Overview & Deployment Readiness Summary

**BimodalPsycheAI** is a dual-pathway clinical depression screening platform combining interactive questionnaire screening (PHQ-8) with bimodal voice-first conversational analysis (acoustic prosody/spectral features + participant-only ASR + DistilBERT text representations). Research and model selection on the E-DAIC corpus (`N=163` Train, `N=56` Development, `N=56` quarantined Test) are complete through **Priority 3 (Phase 23)**, establishing frozen unimodal and multimodal fusion baselines ready for **Priority 4 (`ml-engine/` deployment)**.

### Priority Completion Matrix

| Priority / Phase | Scope | Status | Key Outcome |
|:---|:---|:---|:---|
| **Phases 1–18C** | Acoustic & text representation research on E-DAIC | Complete | Frozen DistilBERT (`whole__median`, `concat__mean`, `whole__mean_std`, `middle__mean`) selected over SBERT/TF-IDF/trainable attention |
| **Priority 1 (Phase 21)** | Raw-Audio Feature Parity (`raw_audio_parity_v1/`) | Complete | Live `librosa` MFCC (78-d) + `openSMILE` eGeMAPS (46-d) = 124-d parity verified (`Dev AUC = 0.7008`) |
| **Priority 2 (Phase 22)** | Participant-Only ASR Evaluation (`asr_eval_v1/`) | Complete | `Systran/faster-whisper-small.en` CPU `int8` (`Mean WER = 0.2191`, `RTF = 0.1027`, `655.2 MB` peak RSS) |
| **Priority 3 (Phase 23)** | Unimodal Freeze & Multimodal Fusion (`multimodal_fusion_v1/`) | Complete | `early_ridge` (`Dev Ref CCC = 0.4400`, `Dev ASR CCC = 0.5496`); `early_logreg` (`Dev ASR F1 = 0.4800`, `AUC = 0.7302`); `155/155` tests passing |
| **Pre-Priority 4 Audit** | Repo mapping, `report.md`, `methodology.md` unification | Complete | `report.md` generated; `methodology.md` unified with zero numeric drift |
| **Priority 4** | Production `ml-engine/` FastAPI inference & Dockerization | **Pending (Next)** | Replace skeleton stubs in `ml-engine/app/routers/` with frozen Phase 21–23 artifacts & align port/contract with `backend/` |

### Immediate Pre-Priority-4 Blockers & Notes

1. **ML-Engine Skeleton Stubs**: `ml-engine/app/routers/text_analysis.py`, `voice_analysis.py`, and `fusion.py` currently return placeholder JSON (`{"message": "... module skeleton"}`) and do not yet satisfy `backend/`'s `MlAnalysisClient` (`ModelAnalysisResult`) contract.
2. **Missing Model Artifacts**: `ml-engine/models/` contains only `README.md`; frozen Train-fitted scalers, `Ridge`/`LogisticRegression` weights, Platt calibrators, and thresholds from Phase 23 must be exported into `ml-engine/models/`.
3. **Port & Docker Alignment**: `backend/` and `frontend/lib/api.ts` default to port `8080`, whereas `docker-compose.yml` maps `5000:5000` for `backend` and references `build: ./backend` and `build: ./ml-engine` without `Dockerfile`s present (and omits `frontend` and `mysql` services).

## 2. Complete Repository Structure

- **Git-Tracked Files**: `363` total (`ml-training`: `166`, `backend`: `124`, `frontend`: `48`, `docs`: `12`, `ml-engine`: `10`, root: `0`).
- **Disk Footprint**: `ml-training/` `254202.56 MB` (dominated by `.gitignored` `edaic-woz/`, `outputs/`, and `dataset/`), `frontend/` `814.47 MB` (`node_modules/` + 21 MP4s in `public/`), `.git/` `609.09 MB`, `docs/` `5.48 MB`, `backend/` `0.84 MB`, `ml-engine/` `0.01 MB`.

```text
BimodalPsycheAI/
├── .gitignore                     [tracked] Excludes dataset/, edaic-woz/, outputs/, node_modules/, .next/, target/, project.md
├── README.md                      [tracked] Root project documentation
├── docker-compose.yml             [tracked] Compose definition (backend:5000, ml-engine:8000; Dockerfiles pending)
├── report.md                      [new]     This comprehensive repository & ML catalog report
├── project.md                     [ignored] Local working roadmap & task tracker
├── docs/                          [tracked] 12 architecture, API, and design documents (5.48 MB)
├── frontend/                      [tracked] Next.js 16.3.2 / React 19.2.8 / TS 5 UI + 21 MP4s in public/ (323.24 MB)
│   ├── node_modules/              [ignored] 421.45 MB
│   └── .next/                     [ignored] 69.30 MB
├── backend/                       [tracked] Spring Boot 4.1.1 / Java 27 / MySQL 8 REST API & MlAnalysisClient (124 files)
│   └── target/                    [ignored] 0.52 MB
├── ml-engine/                     [tracked] FastAPI 0.111.0 inference service skeleton (10 files)
└── ml-training/                   [tracked+ignored] Research & training workspace (166 tracked; ~248.2 GB local total)
    ├── code/                      [tracked+new] 25 subfolders, 135 .py files (114 src + 21 tests), 8 legacy .ipynb
    ├── dataset/                   [ignored] 31 directories, 850 files, 2,664.70 MB
    ├── outputs/                   [ignored] 231 directories, 14,275 files, 4,541.80 MB
    ├── edaic-woz/                 [ignored] Raw E-DAIC corpus (5,516 files, 246,987.29 MB)
    └── visualizations/            [ignored] Local diagnostic figures (3.50 MB base + 10 fusion/ PNGs)
```

## 3. Application Services Overview

### Frontend (`frontend/`)
- **Tech Stack**: Next.js 16.3.2, React 19.2.8, TypeScript 5, Tailwind CSS v4, GSAP 3.15.0, Lenis 1.3.26, HTML5 Web Audio API
- **Readiness Status**: `implemented_with_config_caveats`
- **Key Entry Points**: `frontend/app/layout.tsx`, `frontend/app/page.tsx`, `frontend/app/login/page.tsx`, `frontend/app/signup/page.tsx`, `frontend/app/dashboard/page.tsx`, `frontend/app/assessment/[sessionId]/page.tsx`, `frontend/app/account/page.tsx`, `frontend/app/privacy/page.tsx`, `frontend/app/terms/page.tsx`, `frontend/lib/api.ts`, `frontend/lib/auth.ts`
  - Full conversational UI, auth pages, dashboard, and assessment session page are implemented.
  - NEXT_PUBLIC_API_URL defaults to http://localhost:8080 in frontend/lib/api.ts, whereas docker-compose.yml maps backend to port 5000.
  - 21 large MP4 video files (323.24 MB) in public/videos/ are tracked in git and included in the app.
  - No Dockerfile present in frontend/.

### Backend (`backend/`)
- **Tech Stack**: Java 27, Spring Boot 4.1.1, Spring Security, Spring Data JPA, MySQL 8, JJWT 0.13.0, Lombok 1.18.48, Maven Wrapper
- **Readiness Status**: `implemented_blocked_by_ml_engine_and_dockerfile`
- **Key Entry Points**: `backend/src/main/java/com/bimodalpsyche/backend/BackendApplication.java`, `backend/src/main/resources/application.properties`, `backend/src/main/java/com/bimodalpsyche/backend/auth/controller/AuthController.java`, `backend/src/main/java/com/bimodalpsyche/backend/assessment/controller/AssessmentAnalysisController.java`, `backend/src/main/java/com/bimodalpsyche/backend/assessment/service/AssessmentAnalysisService.java`, `backend/src/main/java/com/bimodalpsyche/backend/session/service/MlAnalysisClient.java`, `backend/src/main/java/com/bimodalpsyche/backend/config/SecurityConfig.java`, `backend/src/main/java/com/bimodalpsyche/backend/config/CorsConfig.java`
  - Core REST API, JWT+OTP auth, AES text encryption, audio storage, and 16 unit/integration test files are implemented.
  - MlAnalysisClient expects /orchestrator/sentiment, /orchestrator/crisis, /analyze/voice/, /analyze/text/, and /fusion/ returning ModelAnalysisResult(score, probability, severity).
  - docker-compose.yml specifies build: ./backend on port 5000, but no backend/Dockerfile exists and application.properties does not set server.port (defaults to 8080).

### ML Engine (`ml-engine/`)
- **Tech Stack**: Python, FastAPI 0.111.0, Uvicorn 0.30.0, Pydantic 2.7.0, librosa 0.10.2, numpy 1.26.4, scikit-learn 1.5.0, vaderSentiment 3.3.2, soundfile 0.12.1
- **Readiness Status**: `skeleton_not_deployment_ready`
- **Key Entry Points**: `ml-engine/app/main.py`, `ml-engine/app/routers/orchestrator.py`, `ml-engine/app/routers/text_analysis.py`, `ml-engine/app/routers/voice_analysis.py`, `ml-engine/app/routers/fusion.py`, `ml-engine/app/orchestrator/sentiment_scorer.py`, `ml-engine/app/orchestrator/crisis_detector.py`, `ml-engine/data/question_bank.json`, `ml-engine/models/README.md`
  - /health, /orchestrator/sentiment (VADER), and /orchestrator/crisis (rule-based) are implemented.
  - /analyze/text/, /analyze/voice/, and /fusion/ are skeleton stubs returning {"message": "... module skeleton"}, which are incompatible with backend MlAnalysisClient.
  - ml-engine/models/ contains only README.md; no trained model artifacts (.pt/.pkl/.onnx) are exported or loaded.
  - docker-compose.yml specifies build: ./ml-engine, but no ml-engine/Dockerfile exists.

## 4. Exhaustive `ml-training/` Folder & File Reference

Total cataloged in `ml-training/`: **166** git-tracked files, **135** `.py` files (**114** source/package files + **21** test files), **8** `.ipynb` notebooks, across **25** `code/` subfolders and **5** top-level files, plus **10** fusion diagnostic `.png` figures in `visualizations/fusion/`.

### 4.1 Top-Level `ml-training/` Files

| Path | Tracked | Size (B) | Description |
|:---|:---:|---:|:---|
| `ml-training/BiModelPsycheAI Starting Checklist.md` | Yes | 2971 | Phased project checklist (Phases 0-6) outlining environment setup, manifest creation, PHQ_Score metrics, and classical/deep/literature milestones. |
| `ml-training/index.html` | Yes | 57790 | Unified BimodalPsycheAI multimodal depression detection benchmark HTML report and interactive summary portal. |
| `ml-training/methodology.md` | Yes | 271471 | Comprehensive technical record (~271 KB) of Phases 1-5: E-DAIC workspace audit, schema/delimiter discovery, label integrity, feature extraction, and temporal pooling. |
| `ml-training/model_selection.md` | Yes | 21317 | Master Model Selection & Comparative Performance Report summarizing 480 classical benchmark configs across 5-fold CV, 50-fold repeated CV, and Dev. |
| `ml-training/requirements.txt` | Yes | 139 | Pinned Python dependencies (pandas, numpy, scikit-learn, librosa, torch, transformers, matplotlib, jupyter). |

### 4.2 `ml-training/code/` Folder-by-Folder & File-by-File Reference

#### `ml-training/code/` (root)
*Top-level package entry point and backwards-compatibility re-export shims for core, data, experiments, and scripts modules.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/__init__.py` | Core / Infra | — | Root package marker for BimodalPsycheAI ml-training code. |
| `ml-training/code/config.py` | Phase 4 / Core | — | Backwards-compatibility shim re-exporting central paths and FeatureSpec definitions from core.config. |
| `ml-training/code/dataset_generation.py` | Phase 5 / Data | — | Backwards-compatibility shim re-exporting dataset generation and pooling orchestrators from data.dataset_generation. |
| `ml-training/code/feature_extraction.py` | Phase 4 / Data | — | Backwards-compatibility shim re-exporting acoustic feature extractors from data.feature_extraction. |
| `ml-training/code/pooling.py` | Phase 5 / Data | — | Backwards-compatibility shim re-exporting temporal pooling functions from data.pooling. |
| `ml-training/code/run_repeated_cv.py` | Phase 5 / Experiments | — | Backwards-compatibility shim re-exporting the 50-fold repeated CV classification runner from experiments.run_repeated_cv. |
| `ml-training/code/split_loader.py` | Phase 5 / Data | — | Backwards-compatibility shim re-exporting split-aware dataset loaders from data.split_loader. |
| `ml-training/code/summarize_models.py` | Phase 5 / Scripts | — | Backwards-compatibility shim re-exporting model performance summarization from scripts.summarize_models. |

#### `ml-training/code/core/`
*Central configuration, directory paths, delimiter detection, and FeatureSpec schema definitions for E-DAIC.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/core/__init__.py` | Core / Infra | — | Core package initialization. |
| `ml-training/code/core/config.py` | Phase 4 / Core | `FeatureSpec`, `detect_delimiter(file_path)` | Defines central filesystem paths, FeatureSpec schemas for raw/BoAW acoustic features, and CSV delimiter detection. |

#### `ml-training/code/data/`
*Feature extraction, temporal pooling, split-aware leakage-safe loading, and deep/temporal dataset generation pipelines.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/data/__init__.py` | Phase 4-5 / Data | — | Data package initialization exporting feature extraction, pooling, and split loading interfaces. |
| `ml-training/code/data/dataset_generation.py` | Phase 5 / Data | `load_official_labels_and_splits(labels_dir)`, `validate_dataset_integrity(df, expected_pids, expected_dim, representation, strategy)`, `generate_representation_datasets(representation, participants_df, dataset_dir, force_rebuild, use_extraction_cache)`, `generate_all_datasets(dataset_dir, force_rebuild, use_extraction_cache)` | Generates the 24 pooled classical acoustic benchmark datasets (4 representations x 6 pooling strategies) with isolated labels and manifest. |
| `ml-training/code/data/deep_dataset_builder.py` | Stage 0 / Deep Audio | `process_participant_deep_features(pid, split_name, data_dir, ddof)`, `build_all_deep_pooled_datasets(output_dir, data_dir, labels_dir, max_workers, ddof)` | Extracts, validates, and pools VGG16 (4,096-dim) and DenseNet201 (1,920-dim) CNN audio embeddings across all 275 E-DAIC participants. |
| `ml-training/code/data/feature_extraction.py` | Phase 4 / Data | `FeatureExtractionError`, `ExtractionResult`, `get_feature_path(participant_id, feature_name, data_dir)`, `_save_to_cache(result, cache_dir)`, `_load_from_cache(participant_id, feature_name, source_path, cache_dir)` | Extracts raw eGeMAPS, raw MFCC, BoAW eGeMAPS, and BoAW MFCC sequences with delimiter sniffing and .npz caching. |
| `ml-training/code/data/pooling.py` | Phase 5 / Data | `pool_sequence(X, strategy, ddof, allow_non_finite)`, `compute_all_pooled_variants(X, ddof, allow_non_finite)`, `get_pooled_feature_names(base_feature_names, strategy)` | Implements deterministic temporal pooling (mean, std ddof=1, min, max, mean_std, mean_std_min_max) over sequence matrices. |
| `ml-training/code/data/split_loader.py` | Phase 5 / Data | `SplitIntegrityError`, `OfficialSplits`, `SplitData`, `DatasetSplits`, `load_official_splits(labels_dir)` | Provides leakage-safe, split-aware dataset loading across official Train (163), Dev (56), and Test (56) splits. |
| `ml-training/code/data/temporal_loader.py` | Phase 13B / Deep Audio | `TemporalDataset`, `get_participant_sequence(pid, representation, participant_inventory)`, `load_temporal_dataset(representation, split, labels_dir)`, `compute_participant_balanced_scaler(sequences)`, `pad_collate_fn(batch)` | Loads and caches unpooled window-level CNN embeddings with monotonic timestamp validation and participant-balanced normalization. |

#### `ml-training/code/models/`
*Model registries and architectures for classical classifiers/regressors, MLP prediction heads, and GRU-attention temporal models.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/models/__init__.py` | Phase 4-5 / Models | — | Models package initialization. |
| `ml-training/code/models/classification_models.py` | Phase 4-5 / Models | `ModelSpec`, `_build_dummy()`, `_build_logreg()`, `_build_ridge()`, `_build_linear_svc()` | Registry of 10 standard classical baseline classifiers (Dummy, LogReg, Ridge, LinearSVC, RBF SVC, KNN, GNB, RF, ET, XGBoost) wrapped with StandardScaler. |
| `ml-training/code/models/neural_head.py` | Phase 13A / Deep Audio | `MLPHead`, `save_checkpoint(path, model, scaler, task, config, best_epoch, best_metric_name, best_metric_value, train_history)`, `load_checkpoint(path, device)`, `predict_with_checkpoint(model, scaler, X, task, device)` | Defines the regularized 2-layer MLPHead (LayerNorm + ReLU + Dropout) and checkpoint serialization for deep audio embeddings. |
| `ml-training/code/models/regression_models.py` | Phase 5 / Models | `RegressionModelSpec`, `_build_dummy()`, `_build_linear_regression()`, `_build_ridge()`, `_build_lasso()` | Registry of 10 standard classical baseline regressors (Dummy, Linear, Ridge, Lasso, ElasticNet, SVR, KNN, RF, ET, XGBoost) targeting PHQ_Score. |
| `ml-training/code/models/temporal_model.py` | Phase 13B / Deep Audio | `TemporalGRUAttentionModel`, `save_temporal_checkpoint(path, model, scaler_mean, scaler_scale, task, config, best_epoch, best_metric_name, best_metric_value, train_history)`, `load_temporal_checkpoint(path, device)`, `predict_temporal_sequence(model, sequence, scaler_mean, scaler_scale, task, device)` | Implements TemporalGRUAttentionModel (projection -> GRU -> masked temporal attention pooling) for variable-length CNN embedding sequences. |

#### `ml-training/code/evaluation/`
*Leakage-safe 5-fold cross-validation and official Development split evaluation engines for classification and regression.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/evaluation/__init__.py` | Phase 4-5 / Evaluation | — | Evaluation package initialization. |
| `ml-training/code/evaluation/classification_evaluator.py` | Phase 4 / Evaluation | `DevelopmentResult`, `evaluate_on_development(train_data, dev_data, model_name)` | Fits classification pipelines on full Train (163) and evaluates on official Dev (56), recording predictions and ROC/PR curves. |
| `ml-training/code/evaluation/cross_validation.py` | Phase 4 / Evaluation | `CrossValidationResult`, `run_cross_validation(train_data, model_name, n_splits, random_state)` | Executes training-only 5-fold Stratified CV with in-fold StandardScaler and out-of-fold prediction collection. |
| `ml-training/code/evaluation/regression_evaluator.py` | Phase 5 / Evaluation | `FoldRegressionResult`, `CVRegressionResult`, `DevRegressionResult`, `run_5fold_cv_regression(X_train, y_train, participant_ids, representation, pooling_strategy, model_name, feature_names, n_splits, random_seed)`, `run_development_regression(X_train, y_train, X_dev, y_dev, dev_participant_ids, representation, pooling_strategy, model_name, feature_names)` | Executes 5-fold CV (Train n=163) and Dev evaluation (n=56) for classical regression models with strict leakage guards. |

#### `ml-training/code/experiments/`
*Benchmark orchestration scripts, experiment registry/resume state management, and classical/deep audio experiment runners.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/experiments/__init__.py` | Phase 4-13B / Experiments | — | Experiments package initialization. |
| `ml-training/code/experiments/experiment_registry.py` | Phase 4-5 / Experiments | `build_experiment_id(representation, pooling_strategy, model_name, evaluation_protocol)`, `get_completed_experiment_ids(results_csv_path)`, `save_experiment_config(experiment_id, representation, pooling_strategy, model_name, evaluation_protocol, model_params, feature_count, configs_dir)` | Manages deterministic experiment IDs, JSON config fingerprinting, and resumable CSV tracking. |
| `ml-training/code/experiments/precache_temporal_data.py` | Phase 13B / Experiments | `main()` | Pre-caches unpooled VGG16 and DenseNet201 window sequences to .npz for Train and Dev splits while quarantining Test. |
| `ml-training/code/experiments/run_classical_controlled_benchmark.py` | Phase 9 / Experiments | `run_controlled_classification()`, `run_controlled_regression()`, `generate_master_comparison_tables(df_class_summary, df_reg_summary)`, `main()` | Runs controlled mean_std classical benchmarks (LinearSVC classification, Ridge/XGBoost regression) across 4 acoustic representations. |
| `ml-training/code/experiments/run_classical_final_test.py` | Final Release / Experiments | `run_classification_final_test()`, `run_regression_final_test()`, `build_final_release_artifacts(class_metrics, class_manifest, reg_metrics, reg_manifest)`, `main()` | One-time final classical benchmark evaluation training 9 selected mean_std configurations on Train+Dev (n=219) and evaluating on Test (n=56). |
| `ml-training/code/experiments/run_classification.py` | Phase 4 / Experiments | `get_valid_datasets_from_manifest(manifest_path)`, `run_benchmark(representations_filter, pooling_filter, models_filter, force_rebuild, generate_plots)` | Orchestrates the full classical classification benchmark across all 24 pooled datasets and 10 classifiers (240 configs). |
| `ml-training/code/experiments/run_cnn_embedding_classical_benchmark.py` | Stage 1 / Phase 12 | `compute_sha256(filepath)`, `run_stage1_classification()`, `run_stage1_regression()`, `generate_manifest_and_docs(manifest_entries, class_summary, reg_summary)`, `main()` | Evaluates classical LinearSVC, Ridge, and Dummy baselines on pooled VGG16 and DenseNet201 deep audio embeddings. |
| `ml-training/code/experiments/run_cnn_embedding_neural_head_benchmark.py` | Phase 13A / Deep Audio | `set_seed(seed)`, `compute_sha256(filepath)`, `make_dataloader(X, y, batch_size, shuffle, seed)`, `train_epoch_classification(model, loader, optimizer, criterion)`, `eval_classification(model, X, y, criterion)` | Trains and evaluates regularized PyTorch MLP neural heads on pooled VGG16 and DenseNet201 embeddings for classification and regression. |
| `ml-training/code/experiments/run_cnn_embedding_temporal_benchmark.py` | Phase 13B / Deep Audio | `calculate_classification_metrics(y_true, y_score)`, `calculate_regression_metrics(y_true, y_pred)`, `seed_everything(seed)`, `get_device()`, `train_temporal_epoch(model, loader, optimizer, criterion, scaler, device, use_amp)` | Runs CUDA/AMP-accelerated GRU + masked temporal attention sequence models on unpooled VGG16 and DenseNet201 window embeddings. |
| `ml-training/code/experiments/run_regression.py` | Phase 5 / Experiments | `run_regression_benchmark()` | Orchestrates the full classical regression benchmark across all 24 pooled datasets and 10 regressors targeting PHQ_Score. |
| `ml-training/code/experiments/run_repeated_cv.py` | Phase 5 / Experiments | `run_repeated_cv_benchmark()`, `generate_repeated_cv_plots(df_folds, df_summary)` | Executes 50-fold repeated stratified CV (10 repeats x 5 folds) on Train (n=163) across all 240 classification configs. |
| `ml-training/code/experiments/run_repeated_cv_regression.py` | Phase 5 / Experiments | `run_repeated_cv_regression_benchmark()`, `generate_repeated_cv_regression_plots(df_folds, df_summary, audit_dir)` | Executes 50-fold repeated K-Fold CV (10 repeats x 5 folds) on Train (n=163) across all 240 regression configs. |

#### `ml-training/code/audits/`
*Forensic audit scripts verifying split integrity, metric reproduction, preprocessing isolation, and anomaly diagnostics.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/audits/__init__.py` | Audits | — | Audits package initialization. |
| `ml-training/code/audits/audit_classical_controlled.py` | Phase 9 / Audits | `AuditResult`, `audit_controlled_benchmark()` | Forensic audit verifying participant separation, in-fold scaling, and metric integrity for controlled classical benchmarks. |
| `ml-training/code/audits/audit_phases1_to_4.py` | Phase 4 / Audits | `run_phase1_inventory()`, `run_phase2_split_integrity()`, `run_phase3_metric_verification()`, `run_phase4_original_cv_stability()` | Audits artifact inventory, split integrity, metric recomputation, and 5-fold CV stability for the classification benchmark. |
| `ml-training/code/audits/audit_regression_forensic.py` | Phase 5B / Audits | `record_check(check_id, category, description, status, observed, expected, path, notes)`, `run_audit()` | Independent forensic audit recomputing metrics across all 480 regression prediction files and checking split isolation. |
| `ml-training/code/audits/audit_rf_anomaly.py` | Phase 7 / Audits | `audit_random_forest_anomaly()` | Investigates RandomForest development-split behavior and prediction variance anomalies. |

#### `ml-training/code/scripts/`
*Standalone utility and model summarization scripts.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/scripts/__init__.py` | Scripts | — | Scripts package initialization. |
| `ml-training/code/scripts/summarize_models.py` | Phase 5 / Scripts | `summarize()` | Prints top CV vs. Dev configurations per model family from classification and regression results.csv. |

#### `ml-training/code/utils/`
*Shared classification and regression evaluation metric utilities (F1, ROC-AUC, PR-AUC, CCC, RMSE, MAE, R^2).*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/utils/__init__.py` | Core / Utils | — | Utils package initialization. |
| `ml-training/code/utils/metrics.py` | Phase 4-5 / Utils | `ClassificationMetrics`, `RegressionMetrics`, `compute_classification_metrics(y_true, y_pred, y_score, pos_label)`, `compute_roc_curve_data(y_true, y_score)`, `compute_pr_curve_data(y_true, y_score)` | Computes classification metrics (F1, precision, recall, balanced accuracy, ROC-AUC, PR-AUC) and regression metrics (CCC, RMSE, MAE, R^2). |

#### `ml-training/code/visualization/`
*Core diagnostic plotting utilities (ROC, PR, confusion matrices, residuals) and Phase 20 unified figure generation.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/visualization/__init__.py` | Visualization | — | Visualization package initialization. |
| `ml-training/code/visualization/classification_plots.py` | Phase 4 / Visualization | `plot_roc_curve(roc_data, title, save_path)`, `plot_pr_curve(pr_data, title, save_path, pos_prevalence)`, `plot_confusion_matrix(tn, fp, fn, tp, title, save_path, normalize)`, `plot_model_comparison(results_df, metric_col, title, save_path, top_n)`, `plot_model_pooling_heatmap(results_df, metric_col, title, save_path)` | Generates ROC curves, PR curves, confusion matrices, model comparison bars, and pooling heatmaps for classification. |
| `ml-training/code/visualization/generate_phase20_visualizations.py` | Phase 20 / Visualization | `save_fig(fig, rel_path)`, `generate_text_classification_plots()`, `generate_text_regression_plots()`, `generate_audio_plots()`, `generate_cross_modality_plots()` | Unified publication-grade PNG visualization pipeline covering text, audio, and cross-modality benchmark comparisons. |
| `ml-training/code/visualization/regression_plots.py` | Phase 5 / Visualization | `plot_predicted_vs_actual(y_true, y_pred, experiment_id, ccc, rmse, mae, output_path, protocol)`, `plot_residuals(y_true, y_pred, experiment_id, output_path, protocol)`, `generate_regression_comparison_plots(df_results, output_dir)` | Generates predicted-vs-actual scatter plots, residual histograms, and regression benchmark comparison charts. |

#### `ml-training/code/visualisation/`
*Phase 15 comprehensive model registry, dataset EDA, feature correlation heatmaps, interactive HTML dashboards, and discrepancy auditor.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/visualisation/01_build_inventory_and_registry.py` | Phase 15 / Visualisation | `compute_ccc(y_true, y_pred)`, `scan_artifacts()`, `scan_datasets()`, `build_model_registry()`, `main()` | Scans all datasets and model artifacts to build the master model_registry.csv and dataset coverage inventory. |
| `ml-training/code/visualisation/02_dataset_eda.py` | Phase 15 / Visualisation | `analyze_targets_and_splits()`, `analyze_feature_dimensions()`, `dedicated_mean_vs_mean_std_analysis()`, `main()` | Performs dataset EDA across 28 feature datasets, target distributions, and dedicated mean vs. mean_std comparisons. |
| `ml-training/code/visualisation/03_feature_analysis.py` | Phase 15 / Visualisation | `load_train_features_and_targets()`, `compute_feature_correlations(train_pids, labels_dict)`, `compute_feature_target_associations(train_pids, labels_dict)`, `main()` | Computes Train-only Pearson/Spearman feature-feature correlation matrices and feature-target association statistics. |
| `ml-training/code/visualisation/04_classification_visualizer.py` | Phase 15 / Visualisation | `load_prediction_data(pred_path_str)`, `plot_confusion_matrix(y_true, y_pred, model_id, model_label, split_name, out_path)`, `plot_roc_curve(y_true, y_score, model_id, model_label, split_name, out_path)`, `plot_pr_curve(y_true, y_score, model_id, model_label, split_name, out_path)`, `plot_score_distribution(y_true, y_score, model_id, model_label, split_name, out_path)` | Generates per-model classification diagnostic plots, 4-panel visual cards, markdown cards, and benchmark comparisons. |
| `ml-training/code/visualisation/05_regression_visualizer.py` | Phase 15 / Visualisation | `compute_ccc(y_true, y_pred)`, `get_tier(val)`, `load_regression_data(pred_path_str)`, `plot_actual_vs_predicted(y_true, y_pred, model_id, label, split, out_path, ccc_val, rmse_val, r2_val)`, `plot_residuals(y_true, y_pred, residual, model_id, label, split, out_path)` | Generates per-model regression diagnostic plots (actual-vs-predicted, residuals, severity error), cards, and comparisons. |
| `ml-training/code/visualisation/06_training_diagnostics.py` | Phase 15 / Visualisation | `plot_neural_head_history(csv_path)`, `plot_temporal_history(json_path)`, `main()` | Plots training loss curves and overfitting diagnostics for Phase 13A MLP heads and Phase 13B temporal GRU models. |
| `ml-training/code/visualisation/07_prediction_correlations.py` | Phase 15 / Visualisation | `load_dev_participants()`, `select_representative_models(df_reg, task_name, max_models)`, `analyze_classification_correlations(df_reg, dev_pids)`, `analyze_regression_correlations(df_reg, dev_pids)`, `main()` | Computes Dev-split prediction and residual error correlation matrices across representative classification and regression models. |
| `ml-training/code/visualisation/08_generate_dashboard_and_reports.py` | Phase 15 / Visualisation | `generate_interactive_classification_bubble(df_reg)`, `generate_interactive_regression_scatter(df_reg)`, `generate_interactive_phq_distribution()`, `build_visualization_manifest()`, `generate_html_dashboard(df_reg)` | Generates interactive Plotly HTML charts, visualization_manifest.csv, index.html dashboard, and summary markdown reports. |
| `ml-training/code/visualisation/09_interactive_and_publication_heatmaps.py` | Phase 15 / Visualisation | `load_train_participants()`, `load_all_participants_by_split()`, `save_heatmap_pair(corr_df, title, subtitle, out_base_path, metric_label, annotate, mask_triu, vmin, vmax, center, cmap_name, x_label, y_label)`, `analyze_feature_representation_correlations(train_pids)`, `analyze_mean_vs_std_block_correlations(train_pids)` | Generates paired static PNG and interactive HTML heatmaps for feature correlations, target associations, and model predictions. |
| `ml-training/code/visualisation/10_audit_discrepancy_scanner.py` | Phase 15 / Visualisation | `compute_ccc(y_true, y_pred)`, `build_source_of_truth_map()`, `scan_discrepancies()`, `generate_audit_reports(discrepancies, df_sot)`, `main()` | Forensic discrepancy scanner auditing all 1,033 model configurations, model cards, manifests, and source-of-truth metrics. |
| `ml-training/code/visualisation/__init__.py` | Phase 15 / Visualisation | — | Phase 15 visualization and forensic audit package initialization. |
| `ml-training/code/visualisation/generate_targeted_cards.py` | Phase 12 / Visualisation | — | Helper script generating diagnostic figures and markdown cards for targeted Phase 12 CNN and controlled classical models. |
| `ml-training/code/visualisation/verify_final_audit.py` | Phase 15 / Visualisation | — | Verifies completeness of Phase 15 audit deliverables, model cards, visualization_manifest.csv, index.html links, and zero SVGs. |

#### `ml-training/code/text_baselines_v1/`
*Phase 17A participant-level transcript ingestion, EDA, TF-IDF classical baselines, forensic audit, and calibrated finalization.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/text_baselines_v1/__init__.py` | Phase 17A / Text | — | Phase 17A text baselines package initialization. |
| `ml-training/code/text_baselines_v1/finalize_text_baselines.py` | Phase 17A / Text | `get_feature_extractor(feature_name)`, `concordance_correlation_coefficient(y_true, y_pred)`, `run_classification_finalization(train_df, dev_df, feature_names)`, `run_regression_finalization(train_df, dev_df, feature_names)`, `compile_final_report(cls_summary, reg_summary, out_path)` | Runs calibrated classical text finalization (LinearSVC with OOF threshold tuning, Ridge/SVR) for Word/Char TF-IDF. |
| `ml-training/code/text_baselines_v1/run_forensic_audit.py` | Phase 17A / Text | `concordance_correlation_coefficient(y_true, y_pred)`, `audit_data_integrity()`, `audit_metric_reproduction()`, `run_diagnostic_and_corrective_experiments()`, `run_full_audit()` | Performs data integrity audit, metric reproduction, and diagnostic experiments for Phase 17A text baselines. |
| `ml-training/code/text_baselines_v1/run_phase_17a.py` | Phase 17A / Text | `generate_classification_summary_md(results, out_path)`, `generate_regression_summary_md(results, out_path)`, `generate_all_markdown_reports(results)`, `main()` | Master end-to-end orchestrator for Phase 17A transcript ingestion, EDA, baseline evaluation, and markdown reporting. |
| `ml-training/code/text_baselines_v1/text_evaluator.py` | Phase 17A / Text | `evaluate_classification_cv(train_df, feature_name, n_splits)`, `evaluate_classification_dev(train_df, dev_df, feature_name)`, `evaluate_regression_cv(train_df, feature_name, n_splits)`, `evaluate_regression_dev(train_df, dev_df, feature_name)`, `run_all_text_baselines(transcripts_path, output_dir)` | Evaluates TF-IDF classical classification and regression baselines via 5-fold CV (Train) and Dev holdout. |
| `ml-training/code/text_baselines_v1/text_pipeline.py` | Phase 17A / Text | `build_feature_extractor(feature_name)`, `build_classification_pipeline(feature_name)`, `build_regression_pipeline(feature_name)` | Defines Word TF-IDF, Char TF-IDF, and combined FeatureUnion scikit-learn pipelines for classification and regression. |
| `ml-training/code/text_baselines_v1/transcript_eda.py` | Phase 17A / Text | `compute_distribution_metrics(series)`, `analyze_length_distributions(df)`, `analyze_target_correlations(df)`, `analyze_vocabulary(df)`, `run_transcript_eda(transcripts_path, output_dir)` | Analyzes transcript length distributions, utterance counts, vocabulary, and target correlations across Train and Dev. |
| `ml-training/code/text_baselines_v1/transcript_processor.py` | Phase 17A / Text | `ParticipantTranscriptRecord`, `normalize_text(text)`, `find_transcript_file(data_dir, participant_id)`, `process_single_transcript(file_path, participant_id, metadata)`, `load_all_official_labels(labels_dir)` | Ingests raw E-DAIC participant transcript CSVs, normalizes text, joins official labels, and outputs text_v1 dataset. |

#### `ml-training/code/text_embeddings_v1/`
*Phase 17B frozen sentence-transformer (all-MiniLM-L6-v2) chunked text embedding extraction and classical head evaluation.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/text_embeddings_v1/__init__.py` | Phase 17B / Text | — | Phase 17B transformer text embeddings package initialization. |
| `ml-training/code/text_embeddings_v1/evaluate_embeddings.py` | Phase 17B / Text | `concordance_correlation_coefficient(y_true, y_pred)`, `compute_regression_metrics(y_true, y_pred)`, `compute_classification_metrics(y_true, y_pred, y_score)`, `df_to_markdown(df)`, `run_classification_benchmark(X_train, y_train, pids_train, X_dev, y_dev, pids_dev, feature_name)` | Evaluates classical classification and regression heads on frozen all-MiniLM-L6-v2 participant text embeddings. |
| `ml-training/code/text_embeddings_v1/extract_embeddings.py` | Phase 17B / Text | `set_seed(seed)`, `chunk_transcript(tokenizer, text, participant_id, split, chunk_size, stride)`, `extract_embeddings_for_split(model, df_split, split_name, device)`, `run_extraction()` | Extracts and serializes frozen all-MiniLM-L6-v2 chunked and mean-pooled participant text embeddings across N=275. |

#### `ml-training/code/text_embeddings_tuned_v1/`
*Phase 17B.1 controlled hyperparameter tuning (LinearSVC, Ridge, ElasticNet, SVR) on frozen MiniLM text embeddings.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/text_embeddings_tuned_v1/__init__.py` | Phase 17B.1 / Text | — | Phase 17B.1 tuned text embeddings package initialization. |
| `ml-training/code/text_embeddings_tuned_v1/tune_embeddings.py` | Phase 17B.1 / Text | `concordance_correlation_coefficient(y_true, y_pred)`, `compute_regression_metrics(y_true, y_pred)`, `compute_classification_metrics(y_true, y_pred, y_score)`, `bootstrap_ci(metric_fn, y_true, y_eval, n_bootstraps, ci, seed)`, `load_dataset()` | Runs controlled 5-fold CV grid search for LinearSVC, Ridge, ElasticNet, and SVR on frozen MiniLM embeddings with bootstrap CIs. |

#### `ml-training/code/text_mlp_v1/`
*Phase 17C lightweight 1-layer and 2-layer PyTorch MLP prediction heads trained on frozen transformer text embeddings.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/text_mlp_v1/__init__.py` | Phase 17C / Text | — | Phase 17C lightweight text MLP package initialization. |
| `ml-training/code/text_mlp_v1/mlp_model.py` | Phase 17C / Text | `TextMLPHead`, `save_checkpoint(path, model, scaler, task, config, best_epoch, best_val_metric, train_history)`, `load_checkpoint(path, device)` | Defines configurable 1-layer and 2-layer TextMLPHead PyTorch architectures and checkpoint save/load helpers. |
| `ml-training/code/text_mlp_v1/run_experiments.py` | Phase 17C / Text | `load_data()`, `run_cv_experiment(X_train, y_train, X_dev, y_dev, task, hidden_dims, dropout, lr, weight_decay, batch_size, max_epochs, patience, seed)`, `run_initial_baselines(data)`, `run_hyperparameter_tuning(data)`, `generate_plots(initial_results, tuned_models, data)` | Executes multi-seed MLP baselines, hyperparameter tuning, plots, and comparison reports on frozen text embeddings. |
| `ml-training/code/text_mlp_v1/train_eval.py` | Phase 17C / Text | `set_seed(seed)`, `concordance_correlation_coefficient(y_true, y_pred)`, `compute_regression_metrics(y_true, y_pred)`, `compute_classification_metrics(y_true, y_pred, y_score)`, `bootstrap_ci(metric_fn, y_true, y_eval, n_bootstraps, ci, seed)` | Training and evaluation engine for TextMLPHead with in-fold StandardScaler, validation early stopping, and bootstrap CIs. |

#### `ml-training/code/text_segments_v1/`
*Phase 18A chronological transcript segmentation (Early/Middle/Late tertiles) and robust aggregation on MiniLM chunk embeddings.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/text_segments_v1/extract_chunk_embeddings.py` | Phase 18A / Text | `set_seed(seed)`, `chunk_transcript(tokenizer, text, participant_id, split, chunk_size, stride)`, `run_chunk_extraction()` | Extracts and serializes all 2,163 chunk-level MiniLM embeddings across 275 participants preserving chronological order. |
| `ml-training/code/text_segments_v1/run_experiments.py` | Phase 18A / Text | `set_seed(seed)`, `concordance_correlation_coefficient(y_true, y_pred)`, `compute_classification_metrics(y_true, y_pred, y_score)`, `compute_regression_metrics(y_true, y_pred)`, `bootstrap_ci(metric_fn, y_true, y_eval, n_bootstraps, ci, seed)` | Benchmarks LinearSVC, Ridge, and RBF SVR across segmented (Early/Middle/Late) and robustly aggregated MiniLM representations. |
| `ml-training/code/text_segments_v1/segment_dataset.py` | Phase 18A / Text | `aggregate_mean(embeds)`, `aggregate_median(embeds)`, `aggregate_trimmed_mean(embeds, proportion)`, `aggregate_mean_std(embeds)`, `build_segment_assignments(df_meta)` | Divides participant chunks into Early/Middle/Late tertiles and computes mean, median, trimmed-mean, and mean_std aggregations. |

#### `ml-training/code/text_distilbert_v1/`
*Phase 18B DistilBERT chunk embedding extraction, chronological segmentation, robust aggregation, and benchmark evaluation.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/text_distilbert_v1/extract_chunk_embeddings.py` | Phase 18B / Text | `set_seed(seed)`, `chunk_transcript(tokenizer, text, participant_id, split, chunk_size, stride)`, `encode_chunks_with_pooling(model, tokenizer, chunks, batch_size, device)`, `run_chunk_extraction()` | Extracts frozen 768-dim DistilBERT chunk embeddings using sliding-window tokenization across all 275 participants. |
| `ml-training/code/text_distilbert_v1/run_experiments.py` | Phase 18B / Text | `set_seed(seed)`, `concordance_correlation_coefficient(y_true, y_pred)`, `compute_classification_metrics(y_true, y_pred, y_score)`, `compute_regression_metrics(y_true, y_pred)`, `bootstrap_ci(metric_fn, y_true, y_pred, n_bootstraps, seed)` | Benchmarks LinearSVC and Ridge across DistilBERT whole/segment/aggregated representations with paired bootstrap vs. MiniLM. |
| `ml-training/code/text_distilbert_v1/segment_dataset.py` | Phase 18B / Text | `aggregate_mean(embeds)`, `aggregate_median(embeds)`, `aggregate_trimmed_mean(embeds, proportion)`, `aggregate_mean_std(embeds)`, `build_segment_assignments(df_meta)` | Builds chronological Early/Middle/Late tertile segments and robust aggregations (mean, median, trimmed_mean, mean_std) for DistilBERT. |
| `ml-training/code/text_distilbert_v1/smoke_test.py` | Phase 18B / Text | `run_smoke_test()` | Validates DistilBERT model loading, sliding-window tokenization, and attention-mask-aware mean pooling. |

#### `ml-training/code/text_attention_v1/`
*Phase 18C trainable additive attention pooling over variable-length frozen DistilBERT chunk embedding sequences.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/text_attention_v1/dataset.py` | Phase 18C / Text | `ParticipantSequenceDataset`, `collate_variable_sequences(batch)`, `load_participant_chunk_sequences(dataset_dir, segment_mode)`, `load_targets(labels_dir, task)` | Loads participant-level frozen DistilBERT chunk sequences and provides variable-length padding collation. |
| `ml-training/code/text_attention_v1/generate_remaining_plots.py` | Phase 18C / Text | `main()` | Generates paired bootstrap, training loss curve, and attention weight profile diagnostic plots. |
| `ml-training/code/text_attention_v1/models.py` | Phase 18C / Text | `AdditiveAttentionPooling`, `AttentionClassifier`, `AttentionRegressor` | Implements AdditiveAttentionPooling, AttentionClassifier, and AttentionRegressor over frozen 768-dim DistilBERT sequences. |
| `ml-training/code/text_attention_v1/plots.py` | Phase 18C / Text | `plot_classification_benchmark(df_results, output_path)`, `plot_regression_benchmark(df_results, output_path)`, `plot_cv_fold_variability(fold_records, output_path)`, `plot_seed_stability(seed_records, output_path)`, `plot_paired_bootstrap_differences(df_diffs, output_path)` | Generates 7 publication-quality diagnostic plots comparing attention pooling against fixed-pooling baselines. |
| `ml-training/code/text_attention_v1/run_experiments.py` | Phase 18C / Text | `set_seed(seed)`, `compute_ccc(y_true, y_pred)`, `bootstrap_ci(metric_fn, y_true, y_eval, n_bootstraps, ci, seed)`, `calibrate_threshold(y_true, y_scores, n_candidates)`, `train_fold(model, train_loader, val_loader, optimizer, criterion, device, max_epochs, patience)` | Runs 5-fold CV grid search and multi-seed evaluation for trainable additive attention pooling on DistilBERT chunks. |

#### `ml-training/code/raw_audio_parity_v1/`
*Phase 21 raw WAV audio feature extraction (librosa MFCC, openSMILE eGeMAPS), numerical parity verification, and modality comparison.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/raw_audio_parity_v1/__init__.py` | Phase 21 / Audio Parity | — | Phase 21 raw-audio parity package initialization. |
| `ml-training/code/raw_audio_parity_v1/extract_train_dev.py` | Phase 21 / Audio Parity | `_extract_worker(item)`, `main()` | Parallelized extraction of raw librosa MFCC and openSMILE eGeMAPS features from .wav files for Train (163) and Dev (56). |
| `ml-training/code/raw_audio_parity_v1/extractors.py` | Phase 21 / Audio Parity | `AudioLoadInfo`, `ParticipantRawExtraction`, `get_smile_egemaps()`, `load_audio_mono_16k(wav_path)`, `extract_librosa_mfcc_frames(signal, sr)` | Deterministic CPU extractors for 39-d librosa MFCCs, 23-d openSMILE eGeMAPSv02 LLDs, and mean_std pooling. |
| `ml-training/code/raw_audio_parity_v1/run_modality_comparison.py` | Phase 21 / Audio Parity | `calibrate_threshold_oof(y_true, y_score)`, `bootstrap_classification_ci(y_true, y_pred, y_score, n_boot, seed)`, `bootstrap_regression_ci(y_true, y_pred, n_boot, seed)`, `load_train_dev(csv_name, test_set)`, `run_classification(test_set)` | Controlled Train/Dev comparison of librosa MFCC, openSMILE eGeMAPS, and combined 124-d audio features on Phase 9 folds. |
| `ml-training/code/raw_audio_parity_v1/run_parity_check.py` | Phase 21 / Audio Parity | `select_parity_sample()`, `_process_one_parity(item)`, `main()` | Verifies numerical parity between raw .wav extracted features and legacy E-DAIC CSV features on a 12-participant sample. |

#### `ml-training/code/asr_eval_v1/`
*Phase 22 participant-only audio slicing, Faster-Whisper CPU ASR benchmarking/transcription, and DistilBERT reference-vs-ASR drift evaluation.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/asr_eval_v1/__init__.py` | Phase 22 / ASR Eval | — | Phase 22 participant-only ASR evaluation package initialization. |
| `ml-training/code/asr_eval_v1/asr_transcriber.py` | Phase 22 / ASR Eval | `SlicedAudioResult`, `merge_intervals(intervals)`, `load_and_slice_participant_audio(pid, wav_path, transcript_csv_path)`, `compute_wer_cer(reference, hypothesis)`, `transcribe_audio_segment(model, audio_16k, vad_filter)` | Slices participant-only speech intervals from .wav files and transcribes via Faster-Whisper CPU int8 with WER/CER scoring. |
| `ml-training/code/asr_eval_v1/evaluate_distilbert_drift.py` | Phase 22 / ASR Eval | `set_seed(seed)`, `chunk_transcript(tokenizer, text, participant_id, split, chunk_size, stride)`, `encode_chunks_with_pooling(model, tokenizer, chunks, batch_size, device)`, `aggregate_mean(embeds)`, `aggregate_median(embeds)` | Evaluates frozen Phase 18B DistilBERT + Train-fitted LinearSVC/Ridge on Dev ASR transcripts vs. Reference transcripts. |
| `ml-training/code/asr_eval_v1/run_asr_sample_benchmark.py` | Phase 22 / ASR Eval | `select_balanced_dev_sample()`, `check_hallucination_flags(text, ref_words, hyp_words)`, `main()` | Sequentially benchmarks Faster-Whisper tiny.en, base.en, and small.en on 12 balanced Dev participants for WER, RTF, and RAM. |
| `ml-training/code/asr_eval_v1/transcribe_dev_full.py` | Phase 22 / ASR Eval | `main()` | Transcribes participant-only speech for all 56 Dev participants using the selected Faster-Whisper configuration. |

#### `ml-training/code/multimodal_fusion_v1/`
*Phase 23 unimodal audio/text freezing, early/late/bottleneck multimodal fusion for classification and regression, and bootstrap comparison reports.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/multimodal_fusion_v1/__init__.py` | Phase 23 / Multimodal Fusion | — | Phase 23 unimodal freeze and multimodal fusion package initialization. |
| `ml-training/code/multimodal_fusion_v1/classification_fusion.py` | Phase 23 / Multimodal Fusion | `BottleneckFusionMLP`, `set_global_seed(seed)`, `tune_threshold_f1(y_true, y_score, min_thresh, max_thresh, step)`, `stratified_bootstrap_ci(y_true, y_pred, y_score, n_resamples, seed)`, `load_aligned_feature_bundle(text_rep)` | Evaluates Early Fusion, Late Convex Blend, Late LogReg Meta, and BottleneckFusionMLP for PHQ_Binary on Ref and ASR Dev. |
| `ml-training/code/multimodal_fusion_v1/generate_reports.py` | Phase 23 / Multimodal Fusion | `_paired_bootstrap_cls(df_fuse, df_uni, n_boot, seed)`, `_paired_bootstrap_reg(df_fuse, df_uni, n_boot, seed)`, `main()` | Generates unified multimodal vs. unimodal comparison tables, paired bootstrap deltas, and fusion selection reports. |
| `ml-training/code/multimodal_fusion_v1/regression_fusion.py` | Phase 23 / Multimodal Fusion | `set_deterministic_seed(seed)`, `compute_full_metrics(y_true, y_pred, with_bootstrap, seed)`, `_better_score(cand_ccc, cand_rmse, best_ccc, best_rmse)`, `load_aligned_data(repo_root)`, `_scale_concat_blocks(X_a_tr, X_t_tr, X_a_ev, X_t_ev)` | Evaluates Early Fusion (Ridge, RBF SVR), Late Convex Blend, and Nested Ridge Meta-Learner for PHQ_Score on Ref and ASR Dev. |
| `ml-training/code/multimodal_fusion_v1/unimodal_freeze.py` | Phase 23 / Multimodal Fusion | `calibrate_threshold_oof(y_true, scores)`, `load_text_split(rep, split, source)`, `run_frozen_classifier(name, X_tr, y_tr, pids_tr, X_dv_ref, pids_dv_ref, y_dv_ref, X_dv_asr, pids_dv_asr, y_dv_asr, folds, C, class_weight)`, `run_frozen_regressor(name, model_kind, X_tr, y_tr, pids_tr, X_dv_ref, pids_dv_ref, y_dv_ref, X_dv_asr, pids_dv_asr, y_dv_asr, folds, alpha)`, `main()` | Freezes Phase 21 audio and Phase 18B/22 text candidates on identical Train/Dev splits and exports canonical OOF/Dev predictions. |

#### `ml-training/code/fusion_visualizations_v1/`
*Phase 23 multimodal fusion diagnostic visualization scripts.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/fusion_visualizations_v1/__init__.py` | Phase 23 / Fusion Visualizations | — | Phase 21-23 Fusion Visualization & Unified Portal Package. |
| `ml-training/code/fusion_visualizations_v1/build_unified_index.py` | Phase 23 / Fusion Visualizations | `_extract_css()`, `_extract_original_sections()`, `_row()`, `_build_executive_summary()`, `_build_live_pipeline_section()` | Unified Research & Deployment Portal Builder for BimodalPsycheAI. |
| `ml-training/code/fusion_visualizations_v1/generate_fusion_plots.py` | Phase 23 / Fusion Visualizations | `_save_fig()`, `_load_pred_csv()`, `plot_phase21_raw_audio_parity()`, `plot_phase22_asr_benchmark_and_drift()`, `_compute_unimodal_cls_metrics()` | Phase 21-23 Multimodal Fusion & Live Pipeline Visualization Suite. |

#### `ml-training/code/repo_audit_v1/`
*Pre-Priority 4 repository audit, catalog verification, and report generation.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/repo_audit_v1/__init__.py` | Pre-Priority 4 Audit | — | Pre-Priority 4 repository audit and report generation package. |
| `ml-training/code/repo_audit_v1/build_report.py` | Pre-Priority 4 Audit | `_inspect_py_file()`, `_augment_new_code_folders()`, `main()` | Generate BimodalPsycheAI/report.md from Stage 1 audit JSONs and live directory scans. |

#### `ml-training/code/notebooks/`
*Legacy Phase 1 exploratory Jupyter notebooks (plus .ipynb_checkpoints) for initial baseline and MFCC/eGeMAPS prototyping.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/notebooks/Baseline_model- LinearSVC(mean+std+minmax).ipynb` | Phase 1 / Legacy | — | Legacy Phase 1 exploratory Jupyter notebook (Baseline_model- LinearSVC(mean+std+minmax)) used prior to the refactored modular benchmark pipeline. |
| `ml-training/code/notebooks/Baseline_models - LinearSVC(mean).ipynb` | Phase 1 / Legacy | — | Legacy Phase 1 exploratory Jupyter notebook (Baseline_models - LinearSVC(mean)) used prior to the refactored modular benchmark pipeline. |
| `ml-training/code/notebooks/Baseline_models - LinearSVC(mean+std).ipynb` | Phase 1 / Legacy | — | Legacy Phase 1 exploratory Jupyter notebook (Baseline_models - LinearSVC(mean+std)) used prior to the refactored modular benchmark pipeline. |
| `ml-training/code/notebooks/Baseline_models.ipynb` | Phase 1 / Legacy | — | Legacy Phase 1 exploratory Jupyter notebook (Baseline_models) used prior to the refactored modular benchmark pipeline. |
| `ml-training/code/notebooks/MFCC (mean).ipynb` | Phase 1 / Legacy | — | Legacy Phase 1 exploratory Jupyter notebook (MFCC (mean)) used prior to the refactored modular benchmark pipeline. |
| `ml-training/code/notebooks/MFCC (mean+std).ipynb` | Phase 1 / Legacy | — | Legacy Phase 1 exploratory Jupyter notebook (MFCC (mean+std)) used prior to the refactored modular benchmark pipeline. |
| `ml-training/code/notebooks/MFCC(mean+std+minmax).ipynb` | Phase 1 / Legacy | — | Legacy Phase 1 exploratory Jupyter notebook (MFCC(mean+std+minmax)) used prior to the refactored modular benchmark pipeline. |
| `ml-training/code/notebooks/Validation_data.ipynb` | Phase 1 / Legacy | — | Legacy Phase 1 exploratory Jupyter notebook (Validation_data) used prior to the refactored modular benchmark pipeline. |

#### `ml-training/code/tests/`
*Pytest/unittest unit and integration test suites covering Phases 0-23, split integrity, pooling math, metrics, and test-split quarantine.*

| File | Phase / Priority | Key Symbols | Description |
|:---|:---|:---|:---|
| `ml-training/code/tests/__init__.py` | Tests | — | Tests package initialization. |
| `ml-training/code/tests/test_asr_eval_phase22.py` | Phase 22 / Tests | `TestASREvalPhase22` | Unit and integration tests for participant-only audio slicing, ASR evaluation, and DistilBERT drift metrics. |
| `ml-training/code/tests/test_classical_controlled.py` | Phase 9 / Tests | `TestControlledClassicalBenchmark` | Verifies pipeline structure, in-fold scaling, and controlled classical benchmark outputs. |
| `ml-training/code/tests/test_classification_smoke.py` | Phase 4 / Tests | `TestClassificationBenchmarkSmoke` | Smoke test verifying classification CV/Dev execution on raw_egemaps mean_std with Dummy and LogisticRegression. |
| `ml-training/code/tests/test_cnn_embedding_classical_stage1.py` | Stage 1 / Tests | `TestStage1ClassicalBaselines` | Tests Stage 1 classical baselines on VGG16 and DenseNet201 embeddings for artifact structure and metric integrity. |
| `ml-training/code/tests/test_cnn_embedding_neural_head_stage13a.py` | Phase 13A / Tests | `TestStage13ANeuralPredictionHeads` | Tests Phase 13A MLP neural heads on deep audio embeddings for checkpoints, histories, and metrics. |
| `ml-training/code/tests/test_cnn_embedding_temporal_stage13b.py` | Phase 13B / Tests | `test_temporal_model_forward_and_shapes()`, `test_participant_balanced_scaler()`, `test_pad_collate_fn()`, `test_official_test_quarantine()`, `test_checkpoint_roundtrip_fidelity()` | Tests TemporalGRUAttentionModel shapes, masked attention, participant-balanced scaling, and Test-split quarantine. |
| `ml-training/code/tests/test_deep_features_stage0.py` | Stage 0 / Tests | `TestDeepFeaturesStage0` | Validates VGG16 and DenseNet201 pooled dataset dimensions, ddof=1 pooling math, and participant alignment. |
| `ml-training/code/tests/test_feature_extraction.py` | Phase 4 / Tests | `TestFeatureExtraction` | Tests raw/BoAW schema dimensions, delimiter detection, and caching fidelity against raw E-DAIC CSVs. |
| `ml-training/code/tests/test_multimodal_fusion_phase23.py` | Phase 23 / Tests | `TestMultimodalFusionPhase23`, `_collect_json_pid_ints(obj, parent_key)`, `_assert_no_test_pids_in_dir(root_dir, test_pids)` | Tests Stage 2 unimodal freeze artifacts, Stage 3 fusion outputs, and strict Test-split PID quarantine. |
| `ml-training/code/tests/test_pooling_and_dataset.py` | Phase 5 / Tests | `TestPoolingMathematics`, `TestGeneratedDatasetsValidation` | Validates temporal pooling math (mean, std ddof=1, min, max) and all 24 generated master feature datasets. |
| `ml-training/code/tests/test_raw_audio_parity_phase21.py` | Phase 21 / Tests | `TestRawAudioParityPhase21` | Tests synthetic audio extraction shapes, 39-d MFCC / 23-d eGeMAPS dimensions, and Phase 21 parity outputs. |
| `ml-training/code/tests/test_regression_metrics.py` | Phase 5 / Tests | `TestRegressionMetrics` | Unit tests for CCC, RMSE, MAE, and R^2 regression metric calculations. |
| `ml-training/code/tests/test_split_loader.py` | Phase 5 / Tests | `TestSplitLoader` | Tests official split counts (163/56/56), mutual exclusivity, and leakage-safe dataset loading. |
| `ml-training/code/tests/test_text_attention_stage18c.py` | Phase 18C / Tests | `repo_paths()`, `test_phase18c_artifacts_exist(repo_paths)`, `test_chunk_embeddings_shape_and_numerical_integrity(repo_paths)`, `test_chronological_ordering_and_monotonic_indices(repo_paths)`, `test_variable_sequence_batching_and_collate()` | Tests Phase 18C DistilBERT chunk sequence batching, additive attention weights, gradients, and CCC formula. |
| `ml-training/code/tests/test_text_baselines_finalization.py` | Phase 17A / Tests | `finalized_paths()`, `test_finalized_artifacts_exist(finalized_paths)`, `test_participant_alignment_and_quarantine(finalized_paths)`, `test_metric_reproduction_accuracy(finalized_paths)`, `test_char_tfidf_superiority_on_dev(finalized_paths)` | Validates Phase 17A finalized text baseline artifacts, participant alignment, and metric reproduction. |
| `ml-training/code/tests/test_text_baselines_stage17a.py` | Phase 17A / Tests | `test_text_normalization()`, `test_find_and_process_transcript()`, `test_metadata_join_cardinality_and_isolation()`, `test_pipeline_leakage_free_encapsulation()`, `test_concordance_correlation_coefficient()` | Tests transcript normalization, metadata join integrity, leakage-free TF-IDF pipelines, and metrics. |
| `ml-training/code/tests/test_text_distilbert_stage18b.py` | Phase 18B / Tests | `repo_paths()`, `test_phase18b_artifacts_exist(repo_paths)`, `test_distilbert_chunk_embeddings_and_segment_features_shapes(repo_paths)`, `test_participant_alignment_and_cohort_splits(repo_paths)`, `test_official_test_split_quarantine(repo_paths)` | Validates Phase 18B DistilBERT chunk embeddings, segment features, Test quarantine, and metric reproduction. |
| `ml-training/code/tests/test_text_embeddings_stage17b.py` | Phase 17B / Tests | `repo_paths()`, `test_embedding_arrays_and_metadata(repo_paths)`, `test_chunking_metadata_integrity(repo_paths)`, `test_participant_split_alignment_and_quarantine(repo_paths)`, `test_output_artifacts_exist(repo_paths)` | Validates Phase 17B MiniLM embedding shapes, non-finite checks, and classical head metric reproduction. |
| `ml-training/code/tests/test_text_embeddings_tuned_stage17b1.py` | Phase 17B.1 / Tests | `repo_paths()`, `test_tuned_artifacts_exist(repo_paths)`, `test_participant_alignment_and_quarantine(repo_paths)`, `test_classification_metric_reproduction(repo_paths)`, `test_regression_metric_reproduction(repo_paths)` | Validates Phase 17B.1 grid search tuning artifacts and tuned metric reproduction. |
| `ml-training/code/tests/test_text_mlp_stage17c.py` | Phase 17C / Tests | `repo_paths()`, `test_phase17c_artifacts_exist(repo_paths)`, `test_participant_alignment_and_quarantine(repo_paths)`, `test_classification_metrics_reproduction(repo_paths)`, `test_regression_metrics_reproduction(repo_paths)` | Validates Phase 17C TextMLPHead artifacts, unclipped continuous predictions, and manifest integrity. |
| `ml-training/code/tests/test_text_segments_stage18a.py` | Phase 18A / Tests | `repo_paths()`, `test_phase18a_artifacts_exist(repo_paths)`, `test_chunk_embeddings_and_segment_features_shapes(repo_paths)`, `test_participant_alignment_and_quarantine(repo_paths)`, `test_classification_metrics_reproduction(repo_paths)` | Validates Phase 18A MiniLM segment-level embeddings, tertile alignment, and metric reproduction. |

### 4.3 `ml-training/visualizations/fusion/` (Phase 23 Multimodal Fusion Figures)

Found **10** `.png` diagnostic figures (`5330.0 KB` total):

| Figure | Size (KB) | Relative Path |
|:---|---:|:---|
| `end_to_end_modality_progression.png` | 679.0 | `ml-training/visualizations/fusion/end_to_end_modality_progression.png` |
| `phase21_raw_audio_parity_comparison.png` | 330.0 | `ml-training/visualizations/fusion/phase21_raw_audio_parity_comparison.png` |
| `phase22_asr_benchmark_and_drift.png` | 374.7 | `ml-training/visualizations/fusion/phase22_asr_benchmark_and_drift.png` |
| `phase23_classification_confusion_matrices.png` | 321.6 | `ml-training/visualizations/fusion/phase23_classification_confusion_matrices.png` |
| `phase23_classification_fusion_comparison.png` | 542.0 | `ml-training/visualizations/fusion/phase23_classification_fusion_comparison.png` |
| `phase23_classification_roc_pr_curves.png` | 851.2 | `ml-training/visualizations/fusion/phase23_classification_roc_pr_curves.png` |
| `phase23_paired_bootstrap_deltas.png` | 593.5 | `ml-training/visualizations/fusion/phase23_paired_bootstrap_deltas.png` |
| `phase23_regression_actual_vs_predicted.png` | 853.7 | `ml-training/visualizations/fusion/phase23_regression_actual_vs_predicted.png` |
| `phase23_regression_fusion_comparison.png` | 440.3 | `ml-training/visualizations/fusion/phase23_regression_fusion_comparison.png` |
| `phase23_regression_residuals.png` | 343.9 | `ml-training/visualizations/fusion/phase23_regression_residuals.png` |

## 5. Local Data & Output Artifacts Directory Map (`.gitignored`, Zero PII)

> Strictly schema-level, file-count, and disk-footprint inventory. No participant IDs, clinical PHQ-8 labels, or interview transcript contents are included.

### 5.1 `ml-training/dataset/` (31 directories, 2664.70 MB)

| Directory | Files | Extensions | Size (MB) | Purpose |
|:---|---:|:---|---:|:---|
| `ml-training/dataset` | 2 | `.csv`:2 | 0.01 | Root processed dataset directory containing master labels.csv and manifest.csv. |
| `ml-training/dataset/asr_eval_v1` | 5 | `.csv`:4, `.npy`:1 | 1.95 | Phase 22 Dev participant-only ASR transcripts, WER/CER summaries, and reference comparison metadata. |
| `ml-training/dataset/asr_eval_v1/distilbert_features` | 0 | — | 0.00 | Phase 22 Dev ASR DistilBERT chunk embeddings and pooled feature matrices. |
| `ml-training/dataset/asr_eval_v1/distilbert_features/dev` | 10 | `.csv`:6, `.npy`:4 | 1.13 | Phase 22 Dev ASR DistilBERT chunk embeddings and pooled feature matrices. |
| `ml-training/dataset/boaw_egemaps` | 6 | `.csv`:6 | 2.33 | Phase 5 pooled Bag-of-Audio-Words eGeMAPS feature matrices (6 pooling strategies). |
| `ml-training/dataset/boaw_mfcc` | 6 | `.csv`:6 | 2.41 | Phase 5 pooled Bag-of-Audio-Words MFCC feature matrices (6 pooling strategies). |
| `ml-training/dataset/deep_features_v1` | 1 | `.md`:1 | 0.00 | Stage 0 / Phase 13B deep audio feature root and documentation. |
| `ml-training/dataset/deep_features_v1/metadata` | 2 | `.json`:1, `.csv`:1 | 0.06 | Stage 0 participant deep feature inventory and metadata. |
| `ml-training/dataset/deep_features_v1/pooled` | 4 | `.csv`:4 | 50.79 | Stage 0 master pooled VGG16 and DenseNet201 feature CSVs (mean and mean_std). |
| `ml-training/dataset/deep_features_v1/reports` | 1 | `.json`:1 | 0.00 | Stage 0 deep dataset generation summary JSON. |
| `ml-training/dataset/deep_features_v1/temporal_cache` | 438 | `.npz`:438 | 2520.60 | Phase 13B cached unpooled window-level CNN embeddings (.npz) for Train and Dev participants. |
| `ml-training/dataset/multimodal_fusion_v1` | 9 | `.npy`:6, `.csv`:3 | 0.21 | Phase 23 canonical aligned Train/Dev audio+text feature bundles and split indices. |
| `ml-training/dataset/raw_audio_parity_v1` | 5 | `.csv`:4, `.json`:1 | 0.60 | Phase 21 raw .wav extracted librosa MFCC, openSMILE eGeMAPS, and parity check CSVs. |
| `ml-training/dataset/raw_egemaps` | 6 | `.csv`:6 | 0.60 | Phase 5 pooled Raw eGeMAPS feature matrices (6 pooling strategies). |
| `ml-training/dataset/raw_mfcc` | 6 | `.csv`:6 | 1.10 | Phase 5 pooled Raw MFCC feature matrices (6 pooling strategies). |
| `ml-training/dataset/splits` | 0 | — | 0.00 | Exported split-specific CSV subsets for raw_egemaps mean pooling. |
| `ml-training/dataset/splits/raw_egemaps` | 0 | — | 0.00 | Exported split-specific CSV subsets for raw_egemaps mean pooling. |
| `ml-training/dataset/splits/raw_egemaps/mean` | 3 | `.csv`:3 | 0.07 | Exported split-specific CSV subsets for raw_egemaps mean pooling. |
| `ml-training/dataset/text_distilbert_v1` | 7 | `.npy`:1, `.csv`:4, `.json`:2 | 6.65 | Phase 18B chunk-level DistilBERT embeddings (.npy) and chunk metadata. |
| `ml-training/dataset/text_distilbert_v1/features` | 66 | `.npy`:66 | 27.39 | Phase 18B DistilBERT segment-level and aggregated feature matrices by split (train/dev/test). |
| `ml-training/dataset/text_distilbert_v1/features/dev` | 42 | `.csv`:22, `.npy`:20 | 5.63 | Phase 18B DistilBERT segment-level and aggregated feature matrices by split (train/dev/test). |
| `ml-training/dataset/text_distilbert_v1/features/test` | 42 | `.csv`:22, `.npy`:20 | 5.08 | Phase 18B DistilBERT segment-level and aggregated feature matrices by split (train/dev/test). |
| `ml-training/dataset/text_distilbert_v1/features/train` | 42 | `.csv`:22, `.npy`:20 | 16.38 | Phase 18B DistilBERT segment-level and aggregated feature matrices by split (train/dev/test). |
| `ml-training/dataset/text_embeddings_v1` | 0 | — | 0.00 | Phase 17B frozen all-MiniLM-L6-v2 participant text embeddings (.npy) and metadata. |
| `ml-training/dataset/text_embeddings_v1/all_minilm_l6_v2` | 12 | `.csv`:4, `.md`:1, `.npy`:6, `.json`:1 | 1.29 | Phase 17B frozen all-MiniLM-L6-v2 participant text embeddings (.npy) and metadata. |
| `ml-training/dataset/text_segments_v1` | 5 | `.npy`:1, `.json`:2, `.csv`:2 | 3.36 | Phase 18A chunk-level MiniLM embeddings (.npy) and chronological tertile metadata. |
| `ml-training/dataset/text_segments_v1/features` | 0 | — | 0.00 | Phase 18A MiniLM segment-level and aggregated feature matrices by split (train/dev/test). |
| `ml-training/dataset/text_segments_v1/features/dev` | 42 | `.csv`:22, `.npy`:20 | 2.82 | Phase 18A MiniLM segment-level and aggregated feature matrices by split (train/dev/test). |
| `ml-training/dataset/text_segments_v1/features/test` | 42 | `.csv`:22, `.npy`:20 | 2.54 | Phase 18A MiniLM segment-level and aggregated feature matrices by split (train/dev/test). |
| `ml-training/dataset/text_segments_v1/features/train` | 42 | `.csv`:22, `.npy`:20 | 8.20 | Phase 18A MiniLM segment-level and aggregated feature matrices by split (train/dev/test). |
| `ml-training/dataset/text_v1` | 4 | `.md`:1, `.json`:1, `.csv`:2 | 3.49 | Phase 17A normalized participant-level transcript dataset and schema metadata. |

### 5.2 `ml-training/outputs/` (231 directories, 4541.80 MB)

Top-level and primary experiment output folders (aggregating nested subfolders where applicable):

| Directory | Files | Extensions | Size (MB) | Purpose |
|:---|---:|:---|---:|:---|
| `ml-training/outputs` | 0 | — | 0.00 | Root outputs directory containing all experiment results, audits, models, predictions, and visualizations. |
| `ml-training/outputs/asr_eval_audit_v1` | 2 | `.csv`:1, `.md`:1 | 0.01 | Phase 22 ASR evaluation audit logs and check summaries. |
| `ml-training/outputs/asr_eval_v1/audit` | 2 | `.md`:1, `.json`:1 | 0.00 | Phase 22 Faster-Whisper benchmark reports, DistilBERT ASR drift comparisons, and audit artifacts. (Subfolder: audit) |
| `ml-training/outputs/asr_eval_v1/drift` | 7 | `.csv`:6, `.md`:1 | 0.03 | Phase 22 Faster-Whisper benchmark reports, DistilBERT ASR drift comparisons, and audit artifacts. (Subfolder: drift) |
| `ml-training/outputs/asr_eval_v1/reports` | 5 | `.json`:2, `.md`:1, `.csv`:2 | 0.01 | Phase 22 Faster-Whisper benchmark reports, DistilBERT ASR drift comparisons, and audit artifacts. (Subfolder: reports) |
| `ml-training/outputs/classical_controlled/audit` | 2 | `.md`:1, `.csv`:1 | 0.01 | Phase 9 controlled mean_std classical benchmark metrics, configs, predictions, and summaries. (Subfolder: audit) |
| `ml-training/outputs/classical_controlled/classification` | 5 | `.csv`:5 | 0.03 | Phase 9 controlled mean_std classical benchmark metrics, configs, predictions, and summaries. (Subfolder: classification) |
| `ml-training/outputs/classical_controlled/configs` | 10 | `.json`:10 | 0.00 | Phase 9 controlled mean_std classical benchmark metrics, configs, predictions, and summaries. (Subfolder: configs) |
| `ml-training/outputs/classical_controlled/logs` | 1 | `.log`:1 | 0.01 | Phase 9 controlled mean_std classical benchmark metrics, configs, predictions, and summaries. (Subfolder: logs) |
| `ml-training/outputs/classical_controlled/predictions` | 20 | `.csv`:20 | 0.08 | Phase 9 controlled mean_std classical benchmark metrics, configs, predictions, and summaries. (Subfolder: predictions) |
| `ml-training/outputs/classical_controlled/regression` | 5 | `.csv`:5 | 0.05 | Phase 9 controlled mean_std classical benchmark metrics, configs, predictions, and summaries. (Subfolder: regression) |
| `ml-training/outputs/classical_controlled/summaries` | 2 | `.csv`:1, `.md`:1 | 0.01 | Phase 9 controlled mean_std classical benchmark metrics, configs, predictions, and summaries. (Subfolder: summaries) |
| `ml-training/outputs/classical_final_test_v1` | 2 | `.json`:1, `.md`:1 | 0.01 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. |
| `ml-training/outputs/classical_final_test_v1/audit` | 1 | `.md`:1 | 0.00 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: audit) |
| `ml-training/outputs/classical_final_test_v1/configs` | 9 | `.json`:9 | 0.01 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: configs) |
| `ml-training/outputs/classical_final_test_v1/logs` | 1 | `.log`:1 | 0.01 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: logs) |
| `ml-training/outputs/classical_final_test_v1/metrics` | 5 | `.csv`:3, `.json`:2 | 0.01 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: metrics) |
| `ml-training/outputs/classical_final_test_v1/models/classification` | 4 | `.joblib`:4 | 0.02 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: models/classification) |
| `ml-training/outputs/classical_final_test_v1/models/regression` | 5 | `.joblib`:5 | 0.13 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: models/regression) |
| `ml-training/outputs/classical_final_test_v1/predictions/classification` | 4 | `.csv`:4 | 0.01 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: predictions/classification) |
| `ml-training/outputs/classical_final_test_v1/predictions/regression` | 5 | `.csv`:5 | 0.02 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: predictions/regression) |
| `ml-training/outputs/classical_final_test_v1/reports` | 1 | `.md`:1 | 0.00 | One-time final classical benchmark release models, Test predictions, metrics, and audit reports. (Subfolder: reports) |
| `ml-training/outputs/classification` | 2 | `.csv`:2 | 0.00 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). |
| `ml-training/outputs/classification/audit` | 16 | `.md`:2, `.png`:7, `.csv`:6, `.json`:1 | 3.66 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). (Subfolder: audit) |
| `ml-training/outputs/classification/comparisons` | 10 | `.png`:10 | 0.45 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). (Subfolder: comparisons) |
| `ml-training/outputs/classification/configs` | 480 | `.json`:480 | 0.16 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). (Subfolder: configs) |
| `ml-training/outputs/classification/confusion_matrices` | 960 | `.png`:960 | 37.07 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). (Subfolder: confusion_matrices) |
| `ml-training/outputs/classification/curve_data` | 960 | `.json`:960 | 3.33 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). (Subfolder: curve_data) |
| `ml-training/outputs/classification/precision_recall_curves` | 480 | `.png`:480 | 27.31 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). (Subfolder: precision_recall_curves) |
| `ml-training/outputs/classification/predictions` | 480 | `.csv`:480 | 1.21 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). (Subfolder: predictions) |
| `ml-training/outputs/classification/roc_curves` | 480 | `.png`:480 | 31.02 | Phase 4/5 classical classification benchmark configs, predictions, ROC/PR/CM plots, and audit artifacts (240+ configs). (Subfolder: roc_curves) |
| `ml-training/outputs/cnn_embedding_classical_v1` | 2 | `.json`:1, `.md`:1 | 0.01 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. |
| `ml-training/outputs/cnn_embedding_classical_v1/configs` | 10 | `.json`:10 | 0.01 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. (Subfolder: configs) |
| `ml-training/outputs/cnn_embedding_classical_v1/logs` | 1 | `.log`:1 | 0.00 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. (Subfolder: logs) |
| `ml-training/outputs/cnn_embedding_classical_v1/metrics` | 3 | `.csv`:3 | 0.01 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. (Subfolder: metrics) |
| `ml-training/outputs/cnn_embedding_classical_v1/models/classification` | 5 | `.joblib`:5 | 0.56 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. (Subfolder: models/classification) |
| `ml-training/outputs/cnn_embedding_classical_v1/models/regression` | 5 | `.joblib`:5 | 0.49 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. (Subfolder: models/regression) |
| `ml-training/outputs/cnn_embedding_classical_v1/predictions/dev` | 10 | `.csv`:10 | 0.01 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. (Subfolder: predictions/dev) |
| `ml-training/outputs/cnn_embedding_classical_v1/predictions/train_oof` | 10 | `.csv`:10 | 0.04 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. (Subfolder: predictions/train_oof) |
| `ml-training/outputs/cnn_embedding_classical_v1/reports` | 1 | `.md`:1 | 0.01 | Stage 1 / Phase 12 classical ML baseline models, OOF/Dev predictions, and reports on VGG16/DenseNet201. (Subfolder: reports) |
| `ml-training/outputs/cnn_embedding_neural_head_v1` | 2 | `.json`:1, `.md`:1 | 0.01 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. |
| `ml-training/outputs/cnn_embedding_neural_head_v1/configs` | 8 | `.json`:8 | 0.01 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: configs) |
| `ml-training/outputs/cnn_embedding_neural_head_v1/histories` | 16 | `.csv`:8, `.json`:8 | 0.07 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: histories) |
| `ml-training/outputs/cnn_embedding_neural_head_v1/logs` | 1 | `.log`:1 | 0.01 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: logs) |
| `ml-training/outputs/cnn_embedding_neural_head_v1/metrics` | 4 | `.csv`:4 | 0.01 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: metrics) |
| `ml-training/outputs/cnn_embedding_neural_head_v1/models/classification` | 8 | `.pt`:8 | 5.64 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: models/classification) |
| `ml-training/outputs/cnn_embedding_neural_head_v1/models/regression` | 8 | `.pt`:8 | 5.64 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: models/regression) |
| `ml-training/outputs/cnn_embedding_neural_head_v1/predictions/dev` | 8 | `.csv`:8 | 0.01 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: predictions/dev) |
| `ml-training/outputs/cnn_embedding_neural_head_v1/predictions/train_oof` | 8 | `.csv`:8 | 0.04 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: predictions/train_oof) |
| `ml-training/outputs/cnn_embedding_neural_head_v1/reports` | 1 | `.md`:1 | 0.01 | Phase 13A MLP neural head checkpoints (.pt), training histories, predictions, and reports on deep audio embeddings. (Subfolder: reports) |
| `ml-training/outputs/cnn_embedding_temporal_v1` | 2 | `.json`:1, `.md`:1 | 0.00 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. |
| `ml-training/outputs/cnn_embedding_temporal_v1/configs` | 1 | `.json`:1 | 0.00 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. (Subfolder: configs) |
| `ml-training/outputs/cnn_embedding_temporal_v1/histories` | 4 | `.json`:4 | 0.01 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. (Subfolder: histories) |
| `ml-training/outputs/cnn_embedding_temporal_v1/metrics` | 3 | `.csv`:3 | 0.00 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. (Subfolder: metrics) |
| `ml-training/outputs/cnn_embedding_temporal_v1/models/classification` | 2 | `.pt`:2 | 0.86 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. (Subfolder: models/classification) |
| `ml-training/outputs/cnn_embedding_temporal_v1/models/regression` | 2 | `.pt`:2 | 0.86 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. (Subfolder: models/regression) |
| `ml-training/outputs/cnn_embedding_temporal_v1/predictions/dev` | 4 | `.csv`:4 | 0.01 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. (Subfolder: predictions/dev) |
| `ml-training/outputs/cnn_embedding_temporal_v1/predictions/train_oof` | 4 | `.csv`:4 | 0.01 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. (Subfolder: predictions/train_oof) |
| `ml-training/outputs/cnn_embedding_temporal_v1/reports` | 1 | `.md`:1 | 0.00 | Phase 13B GRU+Attention temporal model checkpoints (.pt), histories, predictions, and reports. (Subfolder: reports) |
| `ml-training/outputs/logs` | 1 | `.log`:1 | 0.03 | General execution log files. |
| `ml-training/outputs/model_visualizations_audit_v1` | 6 | `.md`:4, `.csv`:2 | 0.64 | Phase 15 forensic discrepancy scanner outputs, source-of-truth maps, and audit validation reports. |
| `ml-training/outputs/model_visualizations_v1` | 6 | `.csv`:4, `.html`:1, `.md`:1 | 5.97 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. |
| `ml-training/outputs/model_visualizations_v1/classification/calibration_curves` | 524 | `.png`:524 | 29.58 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: classification/calibration_curves) |
| `ml-training/outputs/model_visualizations_v1/classification/comparisons` | 6 | `.png`:6 | 0.58 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: classification/comparisons) |
| `ml-training/outputs/model_visualizations_v1/classification/confusion_matrices` | 524 | `.png`:524 | 25.06 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: classification/confusion_matrices) |
| `ml-training/outputs/model_visualizations_v1/classification/individual_models` | 1028 | `.md`:514, `.png`:514 | 88.73 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: classification/individual_models) |
| `ml-training/outputs/model_visualizations_v1/classification/precision_recall_curves` | 524 | `.png`:524 | 28.88 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: classification/precision_recall_curves) |
| `ml-training/outputs/model_visualizations_v1/classification/roc_curves` | 524 | `.png`:524 | 32.81 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: classification/roc_curves) |
| `ml-training/outputs/model_visualizations_v1/classification/score_distributions` | 524 | `.png`:524 | 27.15 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: classification/score_distributions) |
| `ml-training/outputs/model_visualizations_v1/data_exploration/dataset_coverage` | 5 | `.png`:3, `.html`:1, `.csv`:1 | 1.06 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: data_exploration/dataset_coverage) |
| `ml-training/outputs/model_visualizations_v1/data_exploration/feature_correlations` | 78 | `.png`:29, `.csv`:25, `.html`:24 | 3702.16 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: data_exploration/feature_correlations) |
| `ml-training/outputs/model_visualizations_v1/data_exploration/feature_target_associations` | 6 | `.csv`:2, `.html`:1, `.png`:3 | 1.81 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: data_exploration/feature_target_associations) |
| `ml-training/outputs/model_visualizations_v1/data_exploration/mean_vs_mean_std` | 22 | `.csv`:7, `.html`:6, `.png`:9 | 5.18 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: data_exploration/mean_vs_mean_std) |
| `ml-training/outputs/model_visualizations_v1/data_exploration/target_distributions` | 2 | `.png`:2 | 0.36 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: data_exploration/target_distributions) |
| `ml-training/outputs/model_visualizations_v1/interactive` | 3 | `.html`:3 | 0.10 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: interactive) |
| `ml-training/outputs/model_visualizations_v1/prediction_analysis` | 12 | `.png`:6, `.csv`:3, `.html`:3 | 1.27 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: prediction_analysis) |
| `ml-training/outputs/model_visualizations_v1/regression/actual_vs_predicted` | 530 | `.png`:530 | 37.72 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: regression/actual_vs_predicted) |
| `ml-training/outputs/model_visualizations_v1/regression/comparisons` | 5 | `.png`:5 | 0.59 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: regression/comparisons) |
| `ml-training/outputs/model_visualizations_v1/regression/error_by_severity` | 530 | `.png`:530 | 22.11 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: regression/error_by_severity) |
| `ml-training/outputs/model_visualizations_v1/regression/individual_models` | 1038 | `.md`:519, `.png`:519 | 99.67 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: regression/individual_models) |
| `ml-training/outputs/model_visualizations_v1/regression/residuals` | 530 | `.png`:530 | 49.34 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: regression/residuals) |
| `ml-training/outputs/model_visualizations_v1/reports` | 2 | `.md`:2 | 0.01 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: reports) |
| `ml-training/outputs/model_visualizations_v1/training_diagnostics` | 14 | `.png`:13, `.csv`:1 | 1.94 | Phase 15 comprehensive model registry, 1,033+ model diagnostic cards/plots, heatmaps, and interactive HTML dashboards. (Subfolder: training_diagnostics) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023` | 6 | `.csv`:4, `.html`:1, `.md`:1 | 3.74 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/classification/individual_models` | 514 | `.md`:514 | 0.68 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: classification/individual_models) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/data_exploration/dataset_coverage` | 2 | `.html`:1, `.csv`:1 | 0.05 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: data_exploration/dataset_coverage) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/data_exploration/feature_correlations` | 25 | `.html`:24, `.csv`:1 | 3.59 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: data_exploration/feature_correlations) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/data_exploration/feature_target_associations` | 3 | `.csv`:2, `.html`:1 | 0.78 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: data_exploration/feature_target_associations) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/data_exploration/mean_vs_mean_std` | 13 | `.csv`:7, `.html`:6 | 0.45 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: data_exploration/mean_vs_mean_std) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/interactive` | 3 | `.html`:3 | 0.10 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: interactive) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/prediction_analysis` | 3 | `.html`:3 | 0.06 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: prediction_analysis) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/regression/individual_models` | 518 | `.md`:518 | 0.73 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: regression/individual_models) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/reports` | 2 | `.md`:2 | 0.01 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: reports) |
| `ml-training/outputs/model_visualizations_v1_backup_20261023/training_diagnostics` | 1 | `.csv`:1 | 0.00 | Timestamped backup (2026-10-23) of Phase 15 model_visualizations_v1 markdown cards and HTML artifacts. (Subfolder: training_diagnostics) |
| `ml-training/outputs/multimodal_fusion_audit_v1` | 2 | `.csv`:1, `.md`:1 | 0.01 | Phase 23 multimodal fusion audit summaries and verification checks. |
| `ml-training/outputs/multimodal_fusion_v1/audit` | 2 | `.md`:1, `.json`:1 | 0.00 | Phase 23 unimodal frozen baselines, classification/regression fusion predictions, metrics, and bootstrap comparison reports. (Subfolder: audit) |
| `ml-training/outputs/multimodal_fusion_v1/classification` | 2 | `.csv`:1, `.json`:1 | 0.02 | Phase 23 unimodal frozen baselines, classification/regression fusion predictions, metrics, and bootstrap comparison reports. (Subfolder: classification) |
| `ml-training/outputs/multimodal_fusion_v1/classification/predictions` | 34 | `.csv`:34 | 0.08 | Phase 23 unimodal frozen baselines, classification/regression fusion predictions, metrics, and bootstrap comparison reports. (Subfolder: classification/predictions) |
| `ml-training/outputs/multimodal_fusion_v1/regression` | 2 | `.csv`:1, `.json`:1 | 0.01 | Phase 23 unimodal frozen baselines, classification/regression fusion predictions, metrics, and bootstrap comparison reports. (Subfolder: regression) |
| `ml-training/outputs/multimodal_fusion_v1/regression/predictions` | 36 | `.csv`:36 | 0.08 | Phase 23 unimodal frozen baselines, classification/regression fusion predictions, metrics, and bootstrap comparison reports. (Subfolder: regression/predictions) |
| `ml-training/outputs/multimodal_fusion_v1/reports` | 3 | `.csv`:2, `.md`:1 | 0.02 | Phase 23 unimodal frozen baselines, classification/regression fusion predictions, metrics, and bootstrap comparison reports. (Subfolder: reports) |
| `ml-training/outputs/multimodal_fusion_v1/unimodal_frozen` | 21 | `.csv`:20, `.json`:1 | 0.12 | Phase 23 unimodal frozen baselines, classification/regression fusion predictions, metrics, and bootstrap comparison reports. (Subfolder: unimodal_frozen) |
| `ml-training/outputs/phase_18a_audit` | 1 | `.md`:1 | 0.03 | Phase 18A MiniLM segment-level audit report. |
| `ml-training/outputs/phase_18b_audit` | 1 | `.md`:1 | 0.04 | Phase 18B DistilBERT segment-level audit report. |
| `ml-training/outputs/phase_18c_audit` | 1 | `.md`:1 | 0.03 | Phase 18C DistilBERT attention-pooling audit report. |
| `ml-training/outputs/raw_audio_parity_audit_v1` | 2 | `.csv`:1, `.md`:1 | 0.00 | Phase 21 raw audio parity audit summaries. |
| `ml-training/outputs/raw_audio_parity_v1/audit` | 2 | `.json`:1, `.md`:1 | 0.01 | Phase 21 raw .wav parity metrics, modality comparison predictions, and summary tables. (Subfolder: audit) |
| `ml-training/outputs/raw_audio_parity_v1/parity` | 3 | `.json`:1, `.csv`:1, `.md`:1 | 0.01 | Phase 21 raw .wav parity metrics, modality comparison predictions, and summary tables. (Subfolder: parity) |
| `ml-training/outputs/raw_audio_parity_v1/predictions` | 18 | `.csv`:18 | 0.07 | Phase 21 raw .wav parity metrics, modality comparison predictions, and summary tables. (Subfolder: predictions) |
| `ml-training/outputs/raw_audio_parity_v1/summaries` | 3 | `.csv`:3 | 0.01 | Phase 21 raw .wav parity metrics, modality comparison predictions, and summary tables. (Subfolder: summaries) |
| `ml-training/outputs/regression` | 4 | `.csv`:2, `.md`:2 | 0.35 | Phase 5 classical regression benchmark configs, predictions, residual/scatter plots, and forensic audit artifacts. |
| `ml-training/outputs/regression/audit` | 10 | `.csv`:5, `.md`:1, `.png`:3, `.json`:1 | 3.32 | Phase 5 classical regression benchmark configs, predictions, residual/scatter plots, and forensic audit artifacts. (Subfolder: audit) |
| `ml-training/outputs/regression/comparisons` | 6 | `.png`:6 | 1.27 | Phase 5 classical regression benchmark configs, predictions, residual/scatter plots, and forensic audit artifacts. (Subfolder: comparisons) |
| `ml-training/outputs/regression/configs` | 480 | `.json`:480 | 0.18 | Phase 5 classical regression benchmark configs, predictions, residual/scatter plots, and forensic audit artifacts. (Subfolder: configs) |
| `ml-training/outputs/regression/predictions` | 1440 | `.csv`:480, `.png`:960 | 232.29 | Phase 5 classical regression benchmark configs, predictions, residual/scatter plots, and forensic audit artifacts. (Subfolder: predictions) |
| `ml-training/outputs/text_attention_v1/audit` | 1 | `.md`:1 | 0.01 | Phase 18C attention-pooling CV results, predictions, diagnostic plots, and audit reports. (Subfolder: audit) |
| `ml-training/outputs/text_attention_v1/cv_results` | 4 | `.csv`:4 | 0.01 | Phase 18C attention-pooling CV results, predictions, diagnostic plots, and audit reports. (Subfolder: cv_results) |
| `ml-training/outputs/text_attention_v1/logs` | 1 | `.log`:1 | 0.00 | Phase 18C attention-pooling CV results, predictions, diagnostic plots, and audit reports. (Subfolder: logs) |
| `ml-training/outputs/text_attention_v1/plots` | 7 | `.png`:7 | 2.11 | Phase 18C attention-pooling CV results, predictions, diagnostic plots, and audit reports. (Subfolder: plots) |
| `ml-training/outputs/text_attention_v1/predictions` | 24 | `.csv`:24 | 0.18 | Phase 18C attention-pooling CV results, predictions, diagnostic plots, and audit reports. (Subfolder: predictions) |
| `ml-training/outputs/text_attention_v1/reports` | 3 | `.csv`:2, `.md`:1 | 0.04 | Phase 18C attention-pooling CV results, predictions, diagnostic plots, and audit reports. (Subfolder: reports) |
| `ml-training/outputs/text_baselines_audit_v1` | 8 | `.json`:1, `.csv`:3, `.md`:4 | 0.03 | Phase 17A text baseline forensic audit reports and diagnostic checks. |
| `ml-training/outputs/text_baselines_final_v1` | 1 | `.json`:1 | 0.00 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. |
| `ml-training/outputs/text_baselines_final_v1/classification/metrics` | 5 | `.json`:4, `.csv`:1 | 0.01 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. (Subfolder: classification/metrics) |
| `ml-training/outputs/text_baselines_final_v1/classification/predictions` | 6 | `.csv`:6 | 0.03 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. (Subfolder: classification/predictions) |
| `ml-training/outputs/text_baselines_final_v1/configs` | 2 | `.json`:2 | 0.01 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. (Subfolder: configs) |
| `ml-training/outputs/text_baselines_final_v1/cross_validation` | 6 | `.csv`:6 | 0.05 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. (Subfolder: cross_validation) |
| `ml-training/outputs/text_baselines_final_v1/development` | 8 | `.csv`:8 | 0.02 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. (Subfolder: development) |
| `ml-training/outputs/text_baselines_final_v1/regression/metrics` | 5 | `.json`:4, `.csv`:1 | 0.01 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. (Subfolder: regression/metrics) |
| `ml-training/outputs/text_baselines_final_v1/regression/predictions` | 6 | `.csv`:6 | 0.04 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. (Subfolder: regression/predictions) |
| `ml-training/outputs/text_baselines_final_v1/reports` | 1 | `.md`:1 | 0.01 | Phase 17A calibrated final classical text baseline metrics, predictions, configs, and reports. (Subfolder: reports) |
| `ml-training/outputs/text_baselines_v1/classification/metrics` | 6 | `.json`:6 | 0.01 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: classification/metrics) |
| `ml-training/outputs/text_baselines_v1/classification/predictions` | 6 | `.csv`:6 | 0.02 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: classification/predictions) |
| `ml-training/outputs/text_baselines_v1/classification/reports` | 1 | `.md`:1 | 0.00 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: classification/reports) |
| `ml-training/outputs/text_baselines_v1/configs` | 1 | `.json`:1 | 0.00 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: configs) |
| `ml-training/outputs/text_baselines_v1/cross_validation` | 10 | `.csv`:8, `.json`:2 | 0.06 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: cross_validation) |
| `ml-training/outputs/text_baselines_v1/development` | 10 | `.csv`:8, `.json`:2 | 0.02 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: development) |
| `ml-training/outputs/text_baselines_v1/eda` | 4 | `.csv`:2, `.json`:1, `.md`:1 | 0.01 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: eda) |
| `ml-training/outputs/text_baselines_v1/regression/metrics` | 6 | `.json`:6 | 0.01 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: regression/metrics) |
| `ml-training/outputs/text_baselines_v1/regression/predictions` | 6 | `.csv`:6 | 0.03 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: regression/predictions) |
| `ml-training/outputs/text_baselines_v1/regression/reports` | 1 | `.md`:1 | 0.00 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: regression/reports) |
| `ml-training/outputs/text_baselines_v1/reports` | 2 | `.md`:2 | 0.02 | Phase 17A initial TF-IDF text baseline EDA, CV/Dev metrics, predictions, and reports. (Subfolder: reports) |
| `ml-training/outputs/text_distilbert_v1/audit` | 4 | `.md`:1, `.json`:2, `.csv`:1 | 0.02 | Phase 18B DistilBERT segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: audit) |
| `ml-training/outputs/text_distilbert_v1/cv_results` | 47 | `.csv`:47 | 0.11 | Phase 18B DistilBERT segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: cv_results) |
| `ml-training/outputs/text_distilbert_v1/plots` | 5 | `.png`:5 | 1.33 | Phase 18B DistilBERT segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: plots) |
| `ml-training/outputs/text_distilbert_v1/predictions` | 94 | `.csv`:94 | 0.54 | Phase 18B DistilBERT segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: predictions) |
| `ml-training/outputs/text_distilbert_v1/reports` | 3 | `.csv`:2, `.md`:1 | 0.05 | Phase 18B DistilBERT segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: reports) |
| `ml-training/outputs/text_embeddings_tuned_v1` | 1 | `.json`:1 | 0.00 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. |
| `ml-training/outputs/text_embeddings_tuned_v1/audit` | 1 | `.md`:1 | 0.00 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. (Subfolder: audit) |
| `ml-training/outputs/text_embeddings_tuned_v1/classification/grid_results` | 2 | `.csv`:2 | 0.01 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. (Subfolder: classification/grid_results) |
| `ml-training/outputs/text_embeddings_tuned_v1/classification/metrics` | 3 | `.csv`:1, `.json`:2 | 0.00 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. (Subfolder: classification/metrics) |
| `ml-training/outputs/text_embeddings_tuned_v1/classification/predictions` | 4 | `.csv`:4 | 0.03 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. (Subfolder: classification/predictions) |
| `ml-training/outputs/text_embeddings_tuned_v1/regression/grid_results` | 8 | `.csv`:8 | 0.09 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. (Subfolder: regression/grid_results) |
| `ml-training/outputs/text_embeddings_tuned_v1/regression/metrics` | 9 | `.csv`:1, `.json`:8 | 0.01 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. (Subfolder: regression/metrics) |
| `ml-training/outputs/text_embeddings_tuned_v1/regression/predictions` | 16 | `.csv`:16 | 0.11 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. (Subfolder: regression/predictions) |
| `ml-training/outputs/text_embeddings_tuned_v1/reports` | 2 | `.csv`:1, `.md`:1 | 0.02 | Phase 17B.1 grid search results, tuned classification/regression metrics, predictions, and audit reports. (Subfolder: reports) |
| `ml-training/outputs/text_embeddings_v1` | 1 | `.json`:1 | 0.00 | Phase 17B frozen MiniLM classical head classification/regression metrics, predictions, and reports. |
| `ml-training/outputs/text_embeddings_v1/classification/metrics` | 3 | `.csv`:1, `.json`:2 | 0.00 | Phase 17B frozen MiniLM classical head classification/regression metrics, predictions, and reports. (Subfolder: classification/metrics) |
| `ml-training/outputs/text_embeddings_v1/classification/predictions` | 4 | `.csv`:4 | 0.02 | Phase 17B frozen MiniLM classical head classification/regression metrics, predictions, and reports. (Subfolder: classification/predictions) |
| `ml-training/outputs/text_embeddings_v1/development` | 2 | `.csv`:2 | 0.00 | Phase 17B frozen MiniLM classical head classification/regression metrics, predictions, and reports. (Subfolder: development) |
| `ml-training/outputs/text_embeddings_v1/regression/metrics` | 3 | `.csv`:1, `.json`:2 | 0.01 | Phase 17B frozen MiniLM classical head classification/regression metrics, predictions, and reports. (Subfolder: regression/metrics) |
| `ml-training/outputs/text_embeddings_v1/regression/predictions` | 4 | `.csv`:4 | 0.02 | Phase 17B frozen MiniLM classical head classification/regression metrics, predictions, and reports. (Subfolder: regression/predictions) |
| `ml-training/outputs/text_embeddings_v1/reports` | 3 | `.csv`:1, `.md`:2 | 0.01 | Phase 17B frozen MiniLM classical head classification/regression metrics, predictions, and reports. (Subfolder: reports) |
| `ml-training/outputs/text_mlp_v1` | 1 | `.json`:1 | 0.00 | Phase 17C lightweight text MLP CV results, metrics, predictions, plots, and comparison reports. |
| `ml-training/outputs/text_mlp_v1/audit` | 1 | `.md`:1 | 0.01 | Phase 17C lightweight text MLP CV results, metrics, predictions, plots, and comparison reports. (Subfolder: audit) |
| `ml-training/outputs/text_mlp_v1/cv_results` | 5 | `.csv`:5 | 0.02 | Phase 17C lightweight text MLP CV results, metrics, predictions, plots, and comparison reports. (Subfolder: cv_results) |
| `ml-training/outputs/text_mlp_v1/metrics` | 1 | `.csv`:1 | 0.00 | Phase 17C lightweight text MLP CV results, metrics, predictions, plots, and comparison reports. (Subfolder: metrics) |
| `ml-training/outputs/text_mlp_v1/plots` | 2 | `.png`:2 | 1.11 | Phase 17C lightweight text MLP CV results, metrics, predictions, plots, and comparison reports. (Subfolder: plots) |
| `ml-training/outputs/text_mlp_v1/predictions` | 16 | `.csv`:16 | 0.09 | Phase 17C lightweight text MLP CV results, metrics, predictions, plots, and comparison reports. (Subfolder: predictions) |
| `ml-training/outputs/text_mlp_v1/reports` | 3 | `.md`:2, `.csv`:1 | 0.02 | Phase 17C lightweight text MLP CV results, metrics, predictions, plots, and comparison reports. (Subfolder: reports) |
| `ml-training/outputs/text_segments_v1/audit` | 2 | `.md`:1, `.csv`:1 | 0.02 | Phase 18A MiniLM segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: audit) |
| `ml-training/outputs/text_segments_v1/cv_results` | 47 | `.csv`:47 | 0.07 | Phase 18A MiniLM segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: cv_results) |
| `ml-training/outputs/text_segments_v1/plots` | 5 | `.png`:5 | 1.22 | Phase 18A MiniLM segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: plots) |
| `ml-training/outputs/text_segments_v1/predictions` | 94 | `.csv`:94 | 0.55 | Phase 18A MiniLM segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: predictions) |
| `ml-training/outputs/text_segments_v1/reports` | 2 | `.csv`:1, `.md`:1 | 0.03 | Phase 18A MiniLM segment benchmark CV results, predictions, plots, and audit reports. (Subfolder: reports) |
| `ml-training/outputs/visualizations/audio` | 7 | `.png`:7 | 0.92 | Phase 20 unified publication-grade PNG figures for audio, text, and cross-modality comparisons. (Subfolder: audio) |
| `ml-training/outputs/visualizations/comparison` | 2 | `.png`:2 | 0.15 | Phase 20 unified publication-grade PNG figures for audio, text, and cross-modality comparisons. (Subfolder: comparison) |
| `ml-training/outputs/visualizations/text` | 16 | `.png`:16 | 2.43 | Phase 20 unified publication-grade PNG figures for audio, text, and cross-modality comparisons. (Subfolder: text) |
| `ml-training/outputs/visualization_audit` | 4 | `.csv`:2, `.md`:2 | 0.15 | Phase 20 visualization audit reports and verification tables. |

## 6. End-to-End Model-to-Deployment Map (Priority 4 `ml-engine/` Targets)

| Pipeline Stage | Frozen Research Script (`ml-training/code/`) | Winning Configuration | Priority 4 `ml-engine/` Target |
|:---|:---|:---|:---|
| **Audio Feature Extraction** | `raw_audio_parity_v1/extractors.py` & `raw_audio_parity_v1/extract_train_dev.py` | `librosa` MFCC (78-d) + `openSMILE` eGeMAPS (46-d), `mean_std` (`ddof=1`), 16 kHz mono | `ml-engine/app/routers/voice_analysis.py` + `ml-engine/models/audio_extractor.py` |
| **Participant-Only ASR** | `asr_eval_v1/asr_transcriber.py` | `Systran/faster-whisper-small.en` (`int8` CPU, `vad_filter=True`, `condition_on_previous_text=False`) | `ml-engine/app/routers/voice_analysis.py` (live speech -> transcript) |
| **Text Representation** | `text_distilbert_v1/` & `asr_eval_v1/evaluate_distilbert_drift.py` | `distilbert/distilbert-base-uncased` (`W=250`, `S=190`, masked mean); `whole__median` / `concat__mean` (cls), `whole__mean_std` (reg) | `ml-engine/app/routers/text_analysis.py` |
| **Classification Fusion** | `multimodal_fusion_v1/classification_fusion.py` | `early_logreg__whole_median` (full cohort, Dev ASR AUC `0.7178`) & `early_logreg__concat_mean` (`K>=3`, Dev ASR F1 `0.4800`) | `ml-engine/app/routers/fusion.py` + `ml-engine/models/cls_fusion.joblib` |
| **Regression Fusion** | `multimodal_fusion_v1/regression_fusion.py` | `early_ridge__audio_combined_124__whole_mean_std` (`alpha=0.001`, unclipped; Dev Ref CCC `0.4400`, Dev ASR CCC `0.5496`) | `ml-engine/app/routers/fusion.py` + `ml-engine/models/reg_fusion.joblib` |

