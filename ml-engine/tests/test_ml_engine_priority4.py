"""Priority 4 Automated Test Suite for BimodalPsycheAI CPU ML Engine."""
from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ML_ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ENGINE_ROOT.parent
if str(ML_ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ENGINE_ROOT))

from app.main import app
from app.services.text_service import extract_text_features


def _make_wav_bytes(duration_sec: float = 1.5, sr: int = 16000, silent: bool = False) -> bytes:
    n = int(duration_sec * sr)
    if silent:
        y = np.zeros(n, dtype=np.float32)
    else:
        t = np.linspace(0, duration_sec, n, endpoint=False, dtype=np.float32)
        y = 0.15 * np.sin(2.0 * np.pi * 220.0 * t) + 0.05 * np.sin(2.0 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_health_and_orchestrator_preserved(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["is_ready"] is True
    assert len(body["loaded_models"]) == 11

    s = client.post("/orchestrator/sentiment", json={"text": "I feel hopeful today."})
    assert s.status_code == 200
    assert -1.0 <= s.json()["sentiment_score"] <= 1.0

    cr = client.post("/orchestrator/crisis", json={"text": "I had a normal week at work."})
    assert cr.status_code == 200
    assert cr.json()["is_crisis"] is False


def test_phase24_sha256_and_reload_parity() -> None:
    p24_manifest = json.loads(
        (REPO_ROOT / "ml-training" / "outputs" / "multimodal_final_test_v1" / "models" / "manifest.json").read_text(encoding="utf-8")
    )
    prod_manifest = json.loads((ML_ENGINE_ROOT / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert prod_manifest["test_pids_in_training"] == 0
    for key, info in p24_manifest["models"].items():
        assert key in prod_manifest["models"]
        assert prod_manifest["models"][key]["sha256"] == info["sha256"]
        path = ML_ENGINE_ROOT / "models" / info["file"]
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        assert h == info["sha256"]
        bundle = joblib.load(path)
        assert isinstance(bundle, dict)
        assert prod_manifest["models"][key]["reload_max_diff"] < 1e-7


def test_ml_analysis_client_strict_4_field_contract(client: TestClient) -> None:
    expected_keys = {"score", "probability", "severity", "explanation"}

    r_txt = client.post("/analyze/text/", json={"text": "I have been feeling tired and unmotivated lately."})
    assert r_txt.status_code == 200
    d_txt = r_txt.json()
    assert set(d_txt.keys()) == expected_keys
    assert 0.0 <= d_txt["score"] <= 24.0
    assert 0.0 <= d_txt["probability"] <= 1.0
    assert d_txt["severity"] in {"LOW", "MODERATE", "HIGH"}
    assert "not a clinical diagnosis" in d_txt["explanation"].lower()

    wav = _make_wav_bytes(duration_sec=1.5, silent=False)
    r_voc = client.post("/analyze/voice/", files={"file": ("sample.wav", wav, "audio/wav")})
    assert r_voc.status_code == 200
    d_voc = r_voc.json()
    assert set(d_voc.keys()) == expected_keys
    assert 0.0 <= d_voc["score"] <= 24.0
    assert 0.0 <= d_voc["probability"] <= 1.0
    assert d_voc["severity"] in {"LOW", "MODERATE", "HIGH"}

    r_fus = client.post(
        "/fusion/",
        json={
            "text_score": d_txt["score"],
            "text_probability": d_txt["probability"],
            "voice_score": d_voc["score"],
            "voice_probability": d_voc["probability"],
        },
    )
    assert r_fus.status_code == 200
    d_fus = r_fus.json()
    assert set(d_fus.keys()) == expected_keys
    assert 0.0 <= d_fus["score"] <= 24.0
    assert 0.0 <= d_fus["probability"] <= 1.0
    assert d_fus["severity"] in {"LOW", "MODERATE", "HIGH"}


def test_voice_silent_and_corrupted_handling(client: TestClient) -> None:
    silent_wav = _make_wav_bytes(duration_sec=1.0, silent=True)
    r_sil = client.post("/analyze/voice/", files={"file": ("silent.wav", silent_wav, "audio/wav")})
    assert r_sil.status_code == 200
    assert r_sil.json()["score"] == 0.0
    assert r_sil.json()["probability"] == 0.0
    assert r_sil.json()["severity"] == "LOW"

    r_bad = client.post("/analyze/voice/", files={"file": ("bad.wav", b"not_a_wav_file", "audio/wav")})
    assert r_bad.status_code == 400


def test_k1_zero_nan_and_k3_dynamic_routing(client: TestClient) -> None:
    reg = app.state.model_registry
    short_res = extract_text_features(
        text="Today was quiet and mostly routine.",
        model=reg.bert_model,
        tokenizer=reg.tokenizer,
    )
    assert short_res.num_chunks == 1
    assert np.all(np.isfinite(short_res.whole_mean_std))
    assert np.allclose(short_res.whole_mean_std[768:], 0.0)

    wav = _make_wav_bytes(duration_sec=1.5, silent=False)
    r_k1 = client.post(
        "/fusion/multimodal",
        files={"file": ("s.wav", wav, "audio/wav")},
        data={"text": "Today was quiet and mostly routine."},
    )
    assert r_k1.status_code == 200
    j_k1 = r_k1.json()
    assert "early_logreg__whole_median" in j_k1["model_variant"]
    assert 0.0 <= j_k1["display_score"] <= 24.0
    assert "not a clinical diagnosis" in j_k1["disclaimer"].lower()
    assert "crisis_detected" not in j_k1
    assert "crisis_screening_performed" not in j_k1

    long_text = " ".join(["I felt exhausted and struggled to focus during the week."] * 75)
    r_k3 = client.post(
        "/fusion/multimodal",
        files={"file": ("s.wav", wav, "audio/wav")},
        data={"text": long_text},
    )
    assert r_k3.status_code == 200
    j_k3 = r_k3.json()
    assert "early_logreg__concat_mean" in j_k3["model_variant"]


@pytest.mark.parametrize(
    ("transcript", "expected_signal"),
    [
        ("I have been thinking about suicide.", True),
        ("I had a normal week at work.", False),
    ],
)
def test_multimodal_crisis_signal_checks_asr_without_returning_transcript(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    transcript: str,
    expected_signal: bool,
) -> None:
    monkeypatch.setattr(
        "app.services.fusion_service._transcribe_audio",
        lambda *_args: transcript,
    )
    wav = _make_wav_bytes(duration_sec=1.5, silent=False)

    response = client.post(
        "/fusion/multimodal",
        files={"file": ("voice.wav", wav, "audio/wav")},
        data={"include_crisis_signal": "true"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["crisis_detected"] is expected_signal
    assert body["crisis_screening_performed"] is True
    assert "transcript" not in body
    assert transcript not in response.text


def test_multimodal_crisis_signal_does_not_screen_provided_text(
    client: TestClient,
) -> None:
    response = client.post(
        "/fusion/multimodal",
        data={
            "text": "I have been thinking about suicide.",
            "typed_response": "true",
            "include_crisis_signal": "true",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["crisis_detected"] is False
    assert body["crisis_screening_performed"] is False


def test_multimodal_422_guardrails_and_fallbacks(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Mismatched participant_id -> 422
    r_pid = client.post(
        "/fusion/multimodal",
        data={"text": "Hello", "participant_id": "P1", "expected_participant_id": "P2"},
    )
    assert r_pid.status_code == 422

    # Mismatched response_id -> 422
    r_rid = client.post(
        "/fusion/multimodal",
        data={"text": "Hello", "response_id": "R1", "expected_response_id": "R2"},
    )
    assert r_rid.status_code == 422

    # Prompt / PHQ-8 leakage attempt -> 422
    r_leak = client.post(
        "/fusion/multimodal",
        data={"text": "Hello", "prompt": "How are you feeling?", "phq8_answers": "[1,2,1]"},
    )
    assert r_leak.status_code == 422

    # Typed response -> text_only_typed_response
    r_typed = client.post(
        "/fusion/multimodal",
        data={"text": "I have been sleeping poorly this week.", "typed_response": "true"},
    )
    assert r_typed.status_code == 200
    assert r_typed.json()["modality_used"] == "text_only_typed_response"

    # Empty ASR (non-speech 60 Hz hum, no text) -> audio_only + low confidence warning
    t = np.linspace(0, 1.5, int(1.5 * 16000), endpoint=False, dtype=np.float32)
    hum = 0.02 * np.sin(2.0 * np.pi * 60.0 * t)
    buf = io.BytesIO()
    sf.write(buf, hum, 16000, format="WAV", subtype="PCM_16")
    monkeypatch.setattr("app.services.fusion_service._transcribe_audio", lambda *_args: "")
    r_asr_empty = client.post(
        "/fusion/multimodal",
        files={"file": ("hum.wav", buf.getvalue(), "audio/wav")},
        data={"include_crisis_signal": "true"},
    )
    assert r_asr_empty.status_code == 200
    j_ae = r_asr_empty.json()
    assert j_ae["modality_used"] == "audio_only"
    assert "low_confidence" in j_ae["quality_status"]
    assert j_ae["crisis_detected"] is False
    assert j_ae["crisis_screening_performed"] is False
