# BimodalPsycheAI — Multimodal Depression Screening System

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)](LICENSE)

**BimodalPsycheAI** is an adaptive, conversational mental health screening-support system that evaluates depressive-symptom risk using bimodal fusion across **acoustic vocal biomarkers** (124-d MFCC + eGeMAPS prosodic & spectral features) and **conversational text dynamics** (participant-only ASR + frozen DistilBERT embeddings), paired with a deterministic **PHQ-8** clinical questionnaire pathway.

For visual workflows and data structures, see [`docs/diagrams/`](docs/diagrams/) for architecture blueprints, Level-0 and Level-1 Data Flow Diagrams (DFD), and sequence diagrams.

> **Non-Diagnostic Screening-Support Disclaimer:** **BimodalPsycheAI is a non-diagnostic mental health screening-support research prototype**, not a clinical diagnostic instrument. Automated acoustic, ASR, linguistic, and multimodal outputs provide probabilistic risk indicators only and do not replace evaluation by a qualified mental health professional.

---



## Tech Stack

### Languages & Runtimes
<p align="left">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Java-27-ED8B00.svg?style=flat&logo=openjdk&logoColor=white" alt="Java" />
  <img src="https://img.shields.io/badge/TypeScript-5.x-3178C6.svg?style=flat&logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/JavaScript-ES2024-F7DF1E.svg?style=flat&logo=javascript&logoColor=black" alt="JavaScript" />
  <img src="https://img.shields.io/badge/SQL-PostgreSQL%20%26%20ANSI%20SQL-4169E1.svg?style=flat&logo=postgresql&logoColor=white" alt="SQL" />
</p>

### Backend & API Gateway
<p align="left">
  <img src="https://img.shields.io/badge/Spring_Boot-4.1.1-6DB33F.svg?style=flat&logo=springboot&logoColor=white" alt="Spring Boot" />
  <img src="https://img.shields.io/badge/Spring_Security-7.x-6DB33F.svg?style=flat&logo=springsecurity&logoColor=white" alt="Spring Security" />
  <img src="https://img.shields.io/badge/Spring_Data_JPA-Hibernate-59666C.svg?style=flat&logo=hibernate&logoColor=white" alt="Spring Data JPA" />
  <img src="https://img.shields.io/badge/JWT-JJWT_0.13.0-000000.svg?style=flat&logo=jsonwebtokens&logoColor=white" alt="JWT" />
  <img src="https://img.shields.io/badge/AES--256-Encrypted_Turn_Storage-1E3D59.svg?style=flat&logo=letsencrypt&logoColor=white" alt="AES-256" />
  <img src="https://img.shields.io/badge/Spring_Mail-SMTP_OTP_Verification-EA4335.svg?style=flat&logo=gmail&logoColor=white" alt="Spring Mail SMTP" />
  <img src="https://img.shields.io/badge/Apache_Maven-3.9+-C71A36.svg?style=flat&logo=apachemaven&logoColor=white" alt="Maven" />
  <img src="https://img.shields.io/badge/Project_Lombok-Boilerplate-BC4522.svg?style=flat&logo=oracle&logoColor=white" alt="Lombok" />
</p>

### Machine Learning, Audio DSP & NLP
<p align="left">
  <img src="https://img.shields.io/badge/FastAPI-0.123.10-009688.svg?style=flat&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Uvicorn-ASGI_Server-499848.svg?style=flat&logo=gunicorn&logoColor=white" alt="Uvicorn" />
  <img src="https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.5.2-F7931E.svg?style=flat&logo=scikitlearn&logoColor=white" alt="Scikit-Learn" />
  <img src="https://img.shields.io/badge/Hugging_Face-Transformers_5.17-FFD21E.svg?style=flat&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/Faster--Whisper-CTranslate2_INT8_%2B_Silero_VAD-412991.svg?style=flat&logo=openai&logoColor=white" alt="Faster-Whisper" />
  <img src="https://img.shields.io/badge/Librosa-0.11.0_Audio_DSP-2B5B84.svg?style=flat&logo=soundcharts&logoColor=white" alt="Librosa" />
  <img src="https://img.shields.io/badge/openSMILE-2.6.0_eGeMAPS-4B8BBE.svg?style=flat&logo=audioboom&logoColor=white" alt="openSMILE" />
  <img src="https://img.shields.io/badge/SoundFile-0.14.0-00599C.svg?style=flat&logo=waveform&logoColor=white" alt="SoundFile" />
  <img src="https://img.shields.io/badge/SciPy-Scientific_Computing-8CAAE6.svg?style=flat&logo=scipy&logoColor=white" alt="SciPy" />
  <img src="https://img.shields.io/badge/XGBoost-Gradient_Boosting-189FDD.svg?style=flat&logo=xgboost&logoColor=white" alt="XGBoost" />
  <img src="https://img.shields.io/badge/Pydantic-Schema_Validation-E92063.svg?style=flat&logo=pydantic&logoColor=white" alt="Pydantic" />
  <img src="https://img.shields.io/badge/Joblib-Model_Serialization-007ACC.svg?style=flat&logo=python&logoColor=white" alt="Joblib" />
  <img src="https://img.shields.io/badge/VADER-Sentiment_Analysis-4B8BBE.svg?style=flat&logo=nltk&logoColor=white" alt="VADER" />
  <img src="https://img.shields.io/badge/Pandas-2.2.3-150458.svg?style=flat&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/NumPy-2.1.3-013243.svg?style=flat&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-3.9+-11557C.svg?style=flat&logo=python&logoColor=white" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Seaborn-0.13+-4C72B0.svg?style=flat&logo=python&logoColor=white" alt="Seaborn" />
  <img src="https://img.shields.io/badge/Plotly-Visualization-3F4F75.svg?style=flat&logo=plotly&logoColor=white" alt="Plotly" />
  <img src="https://img.shields.io/badge/Jupyter-Notebooks-F37626.svg?style=flat&logo=jupyter&logoColor=white" alt="Jupyter" />
</p>

### Deep Learning Architectures & Transformer Embeddings (ML Training)
<p align="left">
  <img src="https://img.shields.io/badge/CNN-VGG16_%26_DenseNet201-00599C.svg?style=flat&logo=pytorch&logoColor=white" alt="CNN" />
  <img src="https://img.shields.io/badge/GRU-Temporal_Sequence_Modeling-008080.svg?style=flat&logo=pytorch&logoColor=white" alt="GRU" />
  <img src="https://img.shields.io/badge/Attention-Additive_%26_Masked_Pooling-8A2BE2.svg?style=flat&logo=pytorch&logoColor=white" alt="Attention" />
  <img src="https://img.shields.io/badge/MiniLM-all--MiniLM--L6--v2-FF6F00.svg?style=flat&logo=huggingface&logoColor=white" alt="MiniLM" />
  <img src="https://img.shields.io/badge/DistilBERT-distilbert--base--uncased-FF9900.svg?style=flat&logo=huggingface&logoColor=black" alt="DistilBERT" />
</p>

### Frontend & Client UI
<p align="left">
  <img src="https://img.shields.io/badge/Next.js-16.3.2-000000.svg?style=flat&logo=nextdotjs&logoColor=white" alt="Next.js" />
  <img src="https://img.shields.io/badge/React-19.2.8-61DAFB.svg?style=flat&logo=react&logoColor=black" alt="React" />
  <img src="https://img.shields.io/badge/HTML5-Web_Audio_API-E34F26.svg?style=flat&logo=html5&logoColor=white" alt="HTML5" />
  <img src="https://img.shields.io/badge/CSS3-Tailwind_v4-1572B6.svg?style=flat&logo=css3&logoColor=white" alt="CSS3" />
</p>

### Databases, Testing & Technical Reporting
<p align="left">
  <img src="https://img.shields.io/badge/Neon-PostgreSQL-00E599.svg?style=flat&logo=neon&logoColor=white" alt="Neon PostgreSQL" />
  <img src="https://img.shields.io/badge/H2-In_Memory_Testing-003B57.svg?style=flat&logo=database&logoColor=white" alt="H2 Database" />
  <img src="https://img.shields.io/badge/Pytest-Automated_Testing-0A9EDC.svg?style=flat&logo=pytest&logoColor=white" alt="Pytest" />
  <img src="https://img.shields.io/badge/KaTeX-Math_Rendering-329B8E.svg?style=flat&logo=latex&logoColor=white" alt="KaTeX" />
  <img src="https://img.shields.io/badge/Docker-Containerization-2496ED.svg?style=flat&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/Docker_Compose-Multi--Container-2496ED.svg?style=flat&logo=docker&logoColor=white" alt="Docker Compose" />
  <img src="https://img.shields.io/badge/Git-Version_Control-F05032.svg?style=flat&logo=git&logoColor=white" alt="Git" />
  <img src="https://img.shields.io/badge/Mermaid.js-Architecture_Diagrams-FF3670.svg?style=flat&logo=mermaid&logoColor=white" alt="Mermaid" />
</p>

---

## Documentation Hub

| Document | Purpose |
|:---|:---|
| [`report.md`](report.md) | Complete repository catalog (`ml-training/` & `ml-engine/`), disk footprints, and deployment readiness map |
| [`report.html`](report.html) | Unified, PDF-exportable technical report combining full methodology with all 42 inline visualizations |
| [`ml-engine/api_report.md`](ml-engine/api_report.md) | Live FastAPI endpoints, strict `MlAnalysisClient` schemas, internal pipeline, and CPU latency/RAM benchmarks |
| [`ml-training/index.html`](ml-training/index.html) | Interactive visualization portal across Phases 1–24 and the **Deployed Models** Official Test gallery |
| [`ml-training/methodology.md`](ml-training/methodology.md) | Complete forensic experimental logbook (Sections 1–27 / Phases 1–25) |
| [`docs/diagrams/`](docs/diagrams/) | System architecture blueprints, DFDs, and sequence diagrams |

---

## System Architecture

BimodalPsycheAI enforces a strict **Dual-Pathway Screening Architecture**:
- **Pathway 1 (Indirect Conversational Screening & Multimodal ML):** Participant speech/text turns are captured and **locked** before the questionnaire begins. Interviewer prompts and PHQ-8 items never enter the ML pipeline.
- **Pathway 2 (Direct PHQ-8 Questionnaire):** Scored deterministically in Spring Boot with **zero ML involvement**, then surfaced side-by-side against Pathway 1 on the comparison dashboard.

```mermaid
flowchart LR
    U["Browser Mic / Text UI (Next.js)"] --> GW["Spring Boot API Gateway (AES-256, JWT, OTP)"]
    GW -->|"Pathway 1: Participant Audio/Text (Locked)"| ML["FastAPI ML Engine (CPU Singleton ModelRegistry)"]
    GW -->|"Pathway 2: Direct PHQ-8 Items"| PHQ["Deterministic PHQ-8 Scorer (Zero ML)"]
    subgraph ML_PIPE["ml-engine/ Inference Pipeline"]
        A["124-d Audio: librosa MFCC + openSMILE eGeMAPS"] --> F["Early Fusion: early_ridge & dynamic K>=3 early_logreg"]
        T["Faster-Whisper small.en INT8 -> DistilBERT (W=250, S=190)"] --> F
        F --> FB["Fallbacks: late_convex (0.10/0.90) & Unimodal"]
    end
    ML --> ML_PIPE
    FB --> DASH["Dual-Pathway Comparison Dashboard"]
    PHQ --> DASH
```

* **`ml-engine/` (Live CPU Inference Service)**: Built with FastAPI and Python. Loads all `.joblib` bundles, `openSMILE` eGeMAPSv01a, `Systran/faster-whisper-small.en` (CPU `int8`), and frozen `distilbert-base-uncased` ($W=250, S=190$) once at startup via `ModelRegistry` (`lifespan`). Implements live 124-d audio extraction, dynamic $K \ge 3$ `early_logreg` / $K < 3$ `early_logreg__whole_median` routing, `early_ridge` regression, `late_convex` and unimodal fallbacks, and strict 4-field `ModelAnalysisResult` parity for Spring Boot's `MlAnalysisClient`.
* **`ml-training/` (Offline E-DAIC Research Pipeline)**: Complete reproducible research environment spanning acoustic benchmarking, text/DistilBERT/attention studies, live raw-audio parity, participant-only ASR drift, unimodal freeze & multimodal fusion, one-time Official Test evaluation, and `.joblib` export (`export_production_models.py`).
* **`backend/` (API Gateway & Core Business Logic)**: Built with Spring Boot 4.1.1 and Java 27. Manages registration, Spring Mail / SMTP email OTP verification, JWT access/refresh authentication, AES-256 encrypted turn/audio storage, deterministic PHQ-8 scoring, crisis resources, and `MlAnalysisClient` integration.
* **`frontend/` (Conversational UI)**: Built with Next.js 16.3.2, React 19.2.8, and TypeScript 5. Captures real-time audio through the browser Web Audio API alongside text responses and avatar video assets.
* **`docs/` & Root Reports**: System synopsis, Mermaid/PNG diagrams (`docs/diagrams/`), [`report.md`](report.md), [`report.html`](report.html), and [`ml-engine/api_report.md`](ml-engine/api_report.md).

---

## Official E-DAIC Test Results (`Train+Dev -> Test N=56`)

All models were refitted once on `Train + Dev` (`N=219` full / `N=211` `concat__mean`, `test_pids_in_training = 0`) with zero post-hoc tuning on the held-out Official E-DAIC Test split (`N=56`):

| Model ID | Task & Routing | Test Reference | Test ASR (`small.en`, WER 0.2857) | Key Takeaway |
|:---|:---|:---|:---|:---|
| **`early_logreg__whole_median`** | Primary Classification ($K \ge 1$, $N=56$) | F1 `0.6275` / AUC `0.8009` | **F1 `0.6977` / AUC `0.8552`** | Balanced Acc **`0.8002`** (`15/17 = 88.2%` recall) |
| **`early_logreg__concat_mean`** | Long-Session Classification ($K \ge 3$) | **F1 `0.6667` / AUC `0.8548`** ($N=45$) | F1 `0.6471` / AUC `0.8281` ($N=46$) | Significant $\Delta F_1 = +0.2151$ over unimodal text (Ref) |
| **`early_ridge__audio_combined_124__whole_mean_std`** | Primary Regression ($N=56$, unclipped) | **CCC `0.5330`** / RMSE `5.6255` | **CCC `0.4495`** / RMSE `6.5527` | Outperforms unimodal text & audio across both conditions |
| **`late_convex`** (`0.10` audio / `0.90` text) | Fallback Regression ($N=56$) | CCC `0.4986` / RMSE `5.7763` | CCC `0.4395` / **RMSE `6.3843`** | Significant $\Delta\text{RMSE} = -0.2528$ over unimodal text (ASR) |

> **CPU Runtime Profile (`ml-engine/api_report.md`)**: On CPU (`bert_device=cpu`, synthetic 10.0s 16 kHz WAV), `ModelRegistry` startup loads in **`10.0979 s`** (`1,218.15 MB` RSS), 124-d audio extraction takes **`3.1173 s`**, Faster-Whisper ASR takes **`2.2805 s`**, DistilBERT takes **`0.2460 s`**, and end-to-end `/fusion/multimodal` completes in **`0.3955 s`** with **`1,401.68 MB` peak RSS**.

---



## Repository Structure

```text
BimodalPsycheAI/
├── .gitignore                                 # Excludes dataset/, edaic-woz/, outputs/, node_modules/, .next/, target/
├── LICENSE                                    # MIT License for source code
├── docker-compose.yml                         # Multi-container orchestration definition
├── README.md                                  # Project overview, documentation hub, architecture & quickstart
├── report.md                                  # Exhaustive ml-engine/ & ml-training/ file-by-file catalog
├── report.html                                # Unified PDF-exportable technical report (Sections 1-27 + 42 figures)
│
├── backend/                                   # Spring Boot 4.1.1 API Gateway (Java 27, Maven)
│   ├── mvnw / mvnw.cmd                        # Cross-platform Maven wrapper
│   ├── pom.xml                                # Spring Web, Security, Data JPA, MySQL, JJWT, Validation
│   └── src/
│       ├── main/java/com/bimodalpsyche/backend/
│       │   ├── BackendApplication.java        # Spring Boot entry point
│       │   ├── auth/                          # JWT filter, OTP & refresh token services
│       │   ├── assessment/                    # Assessment results, modalities, and analysis
│       │   ├── config/                        # Spring Security and CORS filter chains
│       │   ├── crisis/                        # Crisis resource seeding and lookup
│       │   ├── exception/                     # Global exception handlers
│       │   ├── mlmodel/                       # ML model and modality metadata
│       │   ├── question/                      # Question banks, themes, and seeding
│       │   ├── session/                       # Session lifecycle, AES-256 storage & MlAnalysisClient
│       │   └── user/                          # User entity and account repository
│       ├── main/resources/application.properties
│       └── test/                              # Spring Boot integration & unit test suite
│
├── frontend/                                  # Next.js 16.3.2 Conversational UI (React 19, TypeScript 5)
│   ├── app/                                   # Next.js App Router pages (auth, dashboard, assessment)
│   ├── components/                            # Reusable UI & Web Audio capture components
│   ├── lib/api.ts                             # Typed API client
│   └── public/                                # Static avatar video assets
│
├── ml-engine/                                 # FastAPI CPU Inference Service (Python 3.13)
│   ├── api_report.md                          # Live API contracts, schemas & CPU benchmark report
│   ├── requirements.txt                       # FastAPI, Faster-Whisper, openSMILE, Librosa, Transformers, Joblib
│   ├── app/
│   │   ├── main.py                            # FastAPI entry point + lifespan ModelRegistry singleton
│   │   ├── schemas/analysis.py                # Strict ModelAnalysisResult & MultimodalFusionResponse
│   │   ├── services/                          # model_registry.py, audio_service.py, asr_service.py, text_service.py, fusion_service.py
│   │   ├── orchestrator/                      # crisis_detector.py, sentiment_scorer.py
│   │   └── routers/                           # voice_analysis.py, text_analysis.py, fusion.py, orchestrator.py
│   ├── data/question_bank.json                # Structured assessment prompts
│   ├── models/README.md                       # Production .joblib & manifest.json inventory
│   └── tests/test_ml_engine_priority4.py      # Priority 4 contract, parity & edge-case tests (6/6 passing)
│
├── ml-training/                               # Offline ML Pipeline & Benchmark Research Environment
│   ├── index.html                             # Interactive benchmark & Deployed Models visualization portal
│   ├── methodology.md                         # Forensic experimental logbook (Sections 1-27)
│   ├── model_selection.md                     # Model selection rationale & frozen criteria
│   ├── requirements.txt                       # Research & training dependencies
│   ├── benchmarks/                            # Curated classification, regression & comparison CSVs
│   ├── visualizations/                        # 42 tracked diagnostic PNGs: audio/, text/, comparison/, fusion/, deployed/
│   ├── datasets/README.md                     # Clinical dataset access guidelines
│   ├── edaic-woz/                             # [GIT-IGNORED] Private USC E-DAIC corpus & labels
│   ├── dataset/                               # [GIT-IGNORED] Pooled acoustic, DistilBERT, ASR & Test feature caches
│   ├── outputs/                               # [GIT-IGNORED] Experiment metrics, predictions, models & audit logs
│   └── code/                                  # Version-controlled ML research & export codebase
│       ├── export_production_models.py        # Syncs Phase 24 .joblib models & exports unimodal pipelines
│       ├── core/, data/, models/, evaluation/ # Split loaders, pooling, DSP extractors, CV evaluators
│       ├── experiments/, audits/, utils/      # Phase 1-16 benchmarks, forensic audits, bootstrap metrics
│       ├── text_baselines_v1/ ... text_attention_v1/  # Phases 17A-18C NLP & DistilBERT pipelines
│       ├── raw_audio_parity_v1/               # Phase 21 live MFCC + eGeMAPS parity
│       ├── asr_eval_v1/                       # Phase 22 participant-only Faster-Whisper ASR & drift
│       ├── multimodal_fusion_v1/              # Phase 23 unimodal freeze & Dev multimodal fusion
│       ├── multimodal_final_test_v1/          # Phase 24 one-time Train+Dev -> Official Test evaluation
│       ├── fusion_visualizations_v1/          # Phase 21-23 plotting & index.html builder
│       ├── repo_audit_v1/ & documentation_v1/ # Repository catalog & report.md / report.html builders
│       └── tests/                             # Automated pytest suite (160/160 passing)
│
└── docs/                                      # System Specifications & Schemas
    ├── data-use-agreement/                    # Clinical dataset compliance notes
    ├── diagrams/                              # Architecture diagrams (Mermaid sources + PNGs)
    └── synopsis/                              # Project synopsis, clinical motivation, and objectives
```

---

## Detailed Getting Started Guide

### 1. Prerequisites
* **Java**: JDK 27 (`java -version`)
* **Python**: Python 3.10–3.13 with `pip`
* **Database**: PostgreSQL (Neon or local PostgreSQL)
* **Node.js**: Node 18+ and `npm`

### 2. Backend Service (Spring Boot 4)
For Docker Compose, configure `NEON_DB_URL` (PostgreSQL JDBC URL), `NEON_DB_USERNAME`, and `NEON_DB_PASSWORD` in the root `.env`; Compose passes these to the backend as `DB_URL`, `DB_USERNAME`, and `DB_PASSWORD`. Also configure `JWT_SECRET`, `ENCRYPTION_KEY`, `BREVO_API_KEY`, and `MAIL_FROM` (a verified Brevo sender address). `ML_ENGINE_BASE_URL` and `CORS_ALLOWED_ORIGINS` have local-development defaults.

```bash
cd backend
# Run tests
.\mvnw.cmd clean test      # Windows
./mvnw clean test          # Linux / macOS

# Start server
.\mvnw.cmd spring-boot:run # Windows
./mvnw spring-boot:run     # Linux / macOS
```

### 3. ML Serving Engine (FastAPI CPU Inference)
```bash
# 1. Sync/export frozen Phase 24 .joblib models into ml-engine/models/ (from repo root)
python ml-training/code/export_production_models.py

# 2. Install & run ml-engine
cd ml-engine
pip install -r requirements.txt
uvicorn app.main:app --port 8000

# 3. Run Priority 4 ml-engine automated tests (from repo root)
python -m pytest ml-engine/tests -v
```
Interactive OpenAPI docs when running: `http://localhost:8000/docs` and `http://localhost:8000/redoc`.

### 4. ML Training & Benchmark Suite (Offline Research)
```bash
# Run the complete ml-training pytest suite (160 tests across Phases 1-24)
python -m pytest --import-mode=importlib ml-training/code/tests -v
```

### 5. Frontend Client (Next.js)
```bash
cd frontend
npm install
npm run dev
```

---


## License

* **Source Code:** Licensed under the [MIT License](LICENSE).
* **Pre-Trained Model Weights (`ml-engine/models/*.joblib`):** Trained on the USC ICT E-DAIC corpus and restricted strictly to **non-commercial academic research and educational use** in accordance with the USC ICT Data-Use Agreement.

---

## Dataset Notice & Ethics Compliance

This repository utilizes experimental data from the **Extended Distress Analysis Interview Corpus (E-DAIC / DAIC-WOZ)** distributed by the University of Southern California (USC) Institute for Creative Technologies.

* **Data-Use Agreement Compliance**: In strict adherence to the USC ICT data-use agreement, raw audio files, interview transcripts, and clinical PHQ-8/PHQ-9 diagnostic labels are **strictly Git-ignored** and must never be committed to public or private version control.
* **Storage Location**: Authorized researchers should place their approved dataset within `ml-training/edaic-woz/data/` and `ml-training/edaic-woz/labels/`. All pipeline scripts dynamically detect and consume files from this directory automatically.

---

### References & Citations

If you produce a paper or project that in any way utilizes this database, please remember to cite the foundational references below:

1. **The Distress Analysis Interview Corpus (DAIC)**:
   > Gratch J, Artstein R, Lucas GM, Stratou G, Scherer S, Nazarian A, Wood R, Boberg J, DeVault D, Marsella S, Traum DR.  
   > *The Distress Analysis Interview Corpus of human and computer interviews.*  
   > In LREC 2014 May (pp. 3123–3128).  
   > [[Paper Link](http://www.lrec-conf.org/proceedings/lrec2014/pdf/508_Paper.pdf)]

2. **AVEC 2019 Depression Challenge (E-DAIC)**:
   > Ringeval, Fabien, Björn Schuller, Michel Valstar, Nicholas Cummins, Roddy Cowie, Leili Tavabi, Maximilian Schmitt et al.  
   > *"AVEC 2019 Workshop and Challenge: State-of-Mind, Detecting Depression with AI, and Cross-Cultural Affect Recognition."*  
   > In Proceedings of the 9th International on Audio/Visual Emotion Challenge and Workshop, pp. 3–12. ACM, 2019.  
   > [[ACM Digital Library](https://doi.org/10.1145/3347320.3357688)]
