# BimodalPsycheAI `ml-engine/` — Production API & CPU Inference Reference (`api_report.md`)

> **Service**: `BimodalPsycheAI Depression Screening ML Engine` (`FastAPI 0.123.10`, CPU-only) | **Model Baseline**: Phase 24 (`Train + Dev` $N=219$ / $N=211$, `test_pids_in_training = 0`) | **Clinical Framing**: Non-diagnostic depressive-symptom screening support only (never a standalone clinical diagnosis).

---

## 1. Endpoint Index & `backend/` `MlAnalysisClient` Mapping

| Method | Path | Purpose | `backend/` Caller (`MlAnalysisClient.java`) |
|:---|:---|:---|:---|
| `GET` | `/health` | Startup `ModelRegistry` readiness, loaded artifact list, and `test_pids_in_training` check | Health / Compose readiness |
| `POST` | `/orchestrator/sentiment` | VADER compound sentiment score (`[-1.0, 1.0]`) | `analyzeSentiment(text)` |
| `POST` | `/orchestrator/crisis` | Rule-based crisis keyword screening (`is_crisis`) | `detectCrisis(text)` |
| `POST` | `/analyze/text/` | Unimodal DistilBERT + LinearSVC/Ridge screening (`ModelAnalysisResult`) | `analyzeText(text)` |
| `POST` | `/analyze/voice/` | Unimodal 124-d MFCC+eGeMAPS + LinearSVC/Ridge screening (`ModelAnalysisResult`) | `analyzeVoice(file)` |
| `POST` | `/fusion/` | Score/probability late-convex fusion (`ModelAnalysisResult`) | `fuseScores(text, voice)` |
| `POST` | `/fusion/multimodal` | Full Phase 24 Early Fusion (`early_ridge` + dynamic `K>=3` `early_logreg`), ASR, and fallbacks | Extended multimodal screening API |

> **Backend Compatibility Note**: `backend/src/main/resources/application.properties` sets `spring.jackson.deserialization.fail-on-unknown-properties=true`. Accordingly, `/analyze/text/`, `/analyze/voice/`, and `/fusion/` return **strictly** the 4-field `ModelAnalysisResult` schema (`score`, `probability`, `severity`, `explanation`) with `extra="forbid"`.

---

## 2. Per-Endpoint Contracts

### 2.1 `GET /health`
- **200 Response**:
  ```json
  {
    "status": "ok",
    "is_ready": true,
    "ready": true,
    "loaded_models": [
      "early_logreg__whole_median",
      "early_logreg__concat_mean",
      "early_ridge__audio_combined_124__whole_mean_std",
      "late_convex__audio_combined_ridge__text_whole_mean_std_ridge",
      "unimodal_audio_combined_124_cls",
      "unimodal_audio_combined_ridge_reg",
      "unimodal_text_whole_median_cls",
      "unimodal_text_whole_mean_std_ridge_reg",
      "opensmile",
      "faster_whisper",
      "distilbert"
    ],
    "missing_artifacts": [],
    "load_errors": {},
    "manifest_phase": "priority4_production_models",
    "test_pids_in_training": 0,
    "bert_device": "cpu"
  }
  ```

### 2.2 `POST /orchestrator/sentiment` & `POST /orchestrator/crisis`
- **Request (`application/json`)**: `{"text": "<string>"}`
- **200 Responses**:
  - `/orchestrator/sentiment`: `{"sentiment_score": 0.4404}` (`[-1.0, 1.0]`)
  - `/orchestrator/crisis`: `{"is_crisis": false}`
- **Errors**: `422` on invalid JSON / missing `text`.

### 2.3 `POST /analyze/text/`
- **Request (`application/json`)**: `{"text": "<participant_text>", "typed_response": false}` (`extra="ignore"`).
- **200 Response (`ModelAnalysisResult`, `extra="forbid"`)**:
  ```json
  {
    "score": 11.42,
    "probability": 0.64,
    "severity": "MODERATE",
    "explanation": "Unimodal text screening estimate: score 11.42/24 (MODERATE), risk probability 0.64 across 1 chunk(s). This automated screening-support output is not a clinical diagnosis."
  }
  ```
- **Errors**: `200` (empty text returns `0.0 / 0.0 / LOW`), `422` (malformed payload), `503` (models not loaded).

### 2.4 `POST /analyze/voice/`
- **Request (`multipart/form-data`)**: Part `file` (`.wav` audio; auto-downmixed to mono and resampled to `16,000 Hz` if needed).
- **200 Response (`ModelAnalysisResult`, `extra="forbid"`)**:
  ```json
  {
    "score": 8.15,
    "probability": 0.24,
    "severity": "LOW",
    "explanation": "Unimodal voice screening estimate: score 8.15/24 (LOW), risk probability 0.24 (quality_status=ok). This automated screening-support output is not a clinical diagnosis."
  }
  ```
- **Errors**: `200` (`silent_audio` returns `0.0 / 0.0 / LOW`), `400` (`Invalid or corrupted audio payload`), `422` (missing `file`), `503` (models not loaded).

### 2.5 `POST /fusion/`
- **Request (`application/json`)**:
  ```json
  {
    "text_score": 11.42,
    "text_probability": 0.64,
    "voice_score": 8.15,
    "voice_probability": 0.24
  }
  ```
- **200 Response (`ModelAnalysisResult`, `extra="forbid"`)**:
  - Uses Phase 24 `late_convex` weights (`0.10 * voice_score + 0.90 * text_score`, clamped `[0.0, 24.0]`; `0.20 * voice_probability + 0.80 * text_probability`).
  ```json
  {
    "score": 11.09,
    "probability": 0.56,
    "severity": "MODERATE",
    "explanation": "Late-convex bimodal screening estimate (0.10 voice / 0.90 text score; 0.20 / 0.80 risk prob): score 11.09/24 (MODERATE), risk probability 0.56. This automated screening-support output is not a clinical diagnosis."
  }
  ```
- **Errors**: `422` (non-finite values or probability outside `[0.0, 1.0]`).

### 2.6 `POST /fusion/multimodal`
- **Request (`multipart/form-data`)**:
  - `file`: optional `.wav` audio upload
  - `text`: optional participant transcript / typed text
  - `typed_response`: `bool = false`
  - `participant_id`, `expected_participant_id`: optional strings (HTTP `422` if both provided and mismatched)
  - `response_id`, `expected_response_id`: optional strings (HTTP `422` if both provided and mismatched)
  - `use_late_fallback`: `bool = false` (switches regression head to `late_convex`)
  - `include_crisis_signal`: `bool = false` (when true, checks only the ASR transcript and adds `crisis_detected` plus `crisis_screening_performed` to the response; the transcript is never returned)
  - `prompt`, `phq8_answers`: forbidden leakage fields (HTTP `422` if non-empty)
- **200 Response (`MultimodalFusionResponse`)**:
  ```json
  {
    "score": 10.84,
    "probability": 0.52,
    "severity": "MODERATE",
    "explanation": "...",
    "raw_score": 10.84,
    "display_score": 10.84,
    "binary_flag": true,
    "model_variant": "early_logreg__concat_mean + early_ridge__audio_combined_124__whole_mean_std",
    "modality_used": "multimodal",
    "quality_status": "ok",
    "unimodal_breakdown": {
      "audio_raw_score": 8.15,
      "audio_probability": 0.24,
      "text_raw_score": 11.42,
      "text_probability": 0.64,
      "num_chunks": 3
    },
    "participant_id": "P_ANON",
    "response_id": "R_01",
    "disclaimer": "Non-diagnostic screening-support estimate only. Not a clinical diagnosis or substitute for professional mental health evaluation."
  }
  ```
- When `include_crisis_signal=true`, the response additionally contains:
  ```json
  {
    "crisis_detected": false,
    "crisis_screening_performed": true
  }
  ```
  `crisis_screening_performed=false` means ASR produced no transcript to check; it must not be interpreted as a clear screen. The default response omits both fields to preserve compatibility with strict clients.
- **Errors**: `422` (mismatched `participant_id`/`response_id`, non-empty `prompt`/`phq8_answers`, or neither `file` nor `text` provided), `503` (models not ready).

---

## 3. Internal Engine Pipeline & Guardrails

1. **Startup Singleton (`ModelRegistry` via FastAPI `lifespan`)**: Loads all 8 `.joblib` pipelines + `manifest.json` (with SHA-256 verification), `opensmile.Smile` (`eGeMAPSv01a` LLD), `Systran/faster-whisper-small.en` (`device="cpu"`, `compute_type="int8"`), and `distilbert/distilbert-base-uncased` (`device="cpu"`, `eval()`) once at startup.
2. **Audio Branch (124-d CPU)**: Validates `.wav` bytes via `soundfile`, downmixes to mono, resamples to `16 kHz` (`soxr_hq`), flags `silent_audio` (`rms < 1e-6` or `< 0.1s`) / `short_audio` (`< 1.0s`), and pools 39-d `librosa` MFCC + 23-d `openSMILE` eGeMAPS LLDs via `mean_std` (`ddof=1`).
3. **ASR & Text Branch (CPU)**: Runs `faster-whisper-small.en` (`vad_filter=True`, `condition_on_previous_text=False`) with a boilerplate hallucination filter (`"thank you for watching"`, `"please subscribe"`, etc.). Encodes participant-only text via frozen `distilbert-base-uncased` (`W=250`, `S=190`, masked mean pooling) into `whole__median` (768-d), `whole__mean_std` (1,536-d, safe zero-std when `K == 1`), and `concat__mean` (2,304-d when `K >= 3`).
4. **Routing & Fallbacks**:
   - **Multimodal**: `early_ridge__audio_combined_124__whole_mean_std` (unclipped `raw_score` + `[0.0, 24.0]` `display_score`) and dynamic classification routing (`early_logreg__concat_mean` for `K >= 3`, `early_logreg__whole_median` for `K < 3`).
   - **Fallbacks**: `late_convex` (`0.10` audio / `0.90` text) when `use_late_fallback=True`; `text_only` / `text_only_typed_response` when audio is silent/corrupted or `typed_response=True`; `audio_only` with `empty_asr_low_confidence_audio_regression` warning when ASR is empty.
5. **Dual-Pathway Isolation & Privacy**: Prompts, interviewer audio, and PHQ-8 questionnaire answers are strictly excluded; raw audio bytes and participant transcripts are never logged.

---

## 4. Artifact & Dependency Inventory (`ml-engine/models/`)

Reproduce all `.joblib` artifacts and `manifest.json` (`test_pids_in_training = 0`) with:
```bash
python -u ml-training/code/export_production_models.py
```

| Artifact | Role | SHA-256 (Prefix) | Reload Diff |
|:---|:---|:---|---:|
| `early_logreg__whole_median.joblib` | Primary Classification (`K >= 1`) | `6f13a15fe80e...` | `0.00e+00` |
| `early_logreg__concat_mean.joblib` | Primary Classification (`K >= 3`) | `43af04798568...` | `0.00e+00` |
| `early_ridge__audio_combined_124__whole_mean_std.joblib` | Primary Regression | `e637c05754e9...` | `0.00e+00` |
| `late_convex__audio_combined_ridge__text_whole_mean_std_ridge.joblib` | Fallback Regression | `2cfce52e55fa...` | `0.00e+00` |
| `unimodal_audio_combined_124_cls.joblib` | Voice Classifier (`LinearSVC` + Platt) | `1a996fc53985...` | `0.00e+00` |
| `unimodal_audio_combined_ridge_reg.joblib` | Voice Regressor (`Ridge`) | `b917eb7abb66...` | `0.00e+00` |
| `unimodal_text_whole_median_cls.joblib` | Text Classifier (`LinearSVC` + Platt) | `66a2275cdb1f...` | `0.00e+00` |
| `unimodal_text_whole_mean_std_ridge_reg.joblib` | Text Regressor (`Ridge`) | `af76dcc9d2df...` | `0.00e+00` |

Pinned Foundation Models: `Systran/faster-whisper-small.en` (`int8`, CPU) and `distilbert/distilbert-base-uncased` (CPU, `eval()`).

---

## 5. CPU Performance & Test Summary

Measured on CPU (`bert_device=cpu`) using a synthetic 10.0s 16 kHz mono WAV + 12-sentence text (`run_cpu_benchmark.py`, zero official E-DAIC Test audio):

| Stage | Measured Latency (s) | Memory (RSS) |
|:---|---:|---:|
| **Startup `ModelRegistry.load_all()`** | `10.0979` | `1,218.15 MB` |
| **Audio Extraction (124-d MFCC + eGeMAPS)** | `3.1173` | — |
| **Faster-Whisper `small.en` ASR (`int8`)** | `2.2805` | — |
| **DistilBERT Encoding (`W=250, S=190`)** | `0.2460` | — |
| **End-to-End `/fusion/multimodal` (Audio + Text)** | `0.3955` | **`1,401.68 MB` peak** |

- **Priority 4 Test Suite (`ml-engine/tests/test_ml_engine_priority4.py`)**: **`6 passed, 0 failed`** (`33.62 s`).
