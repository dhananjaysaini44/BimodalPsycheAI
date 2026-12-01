from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib

logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DISTILBERT_MODEL_ID = "distilbert/distilbert-base-uncased"
WHISPER_MODEL_ID = "small.en"

EXPECTED_JOBLIB_KEYS: List[str] = [
    "early_logreg__whole_median",
    "early_logreg__concat_mean",
    "early_ridge__audio_combined_124__whole_mean_std",
    "late_convex__audio_combined_ridge__text_whole_mean_std_ridge",
    "unimodal_audio_combined_124_cls",
    "unimodal_audio_combined_ridge_reg",
    "unimodal_text_whole_median_cls",
    "unimodal_text_whole_mean_std_ridge_reg",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    """
    Thread-safe singleton registry that loads all 8 Phase 24 / Priority 4 .joblib
    bundles, manifest.json, openSMILE eGeMAPS, Faster-Whisper (small.en CPU int8),
    and frozen DistilBERT once at startup.
    """

    _instance: Optional["ModelRegistry"] = None
    _init_lock = threading.Lock()

    def __new__(cls) -> "ModelRegistry":
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    inst = super().__new__(cls)
                    inst._initialized = False
                    cls._instance = inst
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._load_lock = threading.Lock()
        self.models_dir: Path = MODELS_DIR
        self.manifest: Dict[str, Any] = {}
        self.bundles: Dict[str, Any] = {}
        self.smile: Any = None
        self.whisper_model: Any = None
        self.tokenizer: Any = None
        self.bert_model: Any = None
        self.bert_device: str = "cpu"
        self.load_errors: Dict[str, str] = {}
        self._loaded_once: bool = False
        self._initialized = True

    def load_all(self, models_dir: Optional[Path] = None, force: bool = False) -> None:
        """Load all ML artifacts idempotently, recording missing/failed items gracefully."""
        with self._load_lock:
            if self._loaded_once and not force:
                return
            if models_dir is not None:
                self.models_dir = Path(models_dir)

            self.manifest = {}
            self.bundles = {}
            self.load_errors = {}

            self._load_manifest_and_joblibs()
            self._load_opensmile()
            self._load_whisper()
            self._load_distilbert()
            self._loaded_once = True

    def _load_manifest_and_joblibs(self) -> None:
        manifest_path = self.models_dir / "manifest.json"
        if not manifest_path.exists():
            self.load_errors["manifest.json"] = f"Missing manifest at {manifest_path}"
        else:
            try:
                self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                self.load_errors["manifest.json"] = f"Failed to parse manifest.json: {exc}"

        manifest_models = self.manifest.get("models", {})
        for key in EXPECTED_JOBLIB_KEYS:
            filename = manifest_models.get(key, {}).get("file", f"{key}.joblib")
            artifact_path = self.models_dir / filename
            if not artifact_path.exists():
                self.load_errors[key] = f"Missing artifact: {artifact_path}"
                continue
            try:
                expected_sha = manifest_models.get(key, {}).get("sha256")
                if expected_sha:
                    actual_sha = _sha256_file(artifact_path)
                    if actual_sha != expected_sha:
                        self.load_errors[key] = (
                            f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual_sha}"
                        )
                        continue
                self.bundles[key] = joblib.load(artifact_path)
            except Exception as exc:
                self.load_errors[key] = f"Failed to load {filename}: {exc}"

    def _load_opensmile(self) -> None:
        if self.smile is not None:
            return
        try:
            import opensmile

            self.smile = opensmile.Smile(
                feature_set=opensmile.FeatureSet.eGeMAPSv01a,
                feature_level=opensmile.FeatureLevel.LowLevelDescriptors,
            )
        except Exception as exc:
            self.load_errors["opensmile"] = f"Failed to initialize openSMILE: {exc}"

    def _load_whisper(self) -> None:
        if self.whisper_model is not None:
            return
        try:
            from faster_whisper import WhisperModel

            self.whisper_model = WhisperModel(
                WHISPER_MODEL_ID,
                device="cpu",
                compute_type="int8",
            )
        except Exception as exc:
            self.load_errors["faster_whisper"] = f"Failed to initialize Faster-Whisper: {exc}"

    def _load_distilbert(self) -> None:
        if self.tokenizer is not None and self.bert_model is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self.bert_device = "cpu"
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_MODEL_ID, local_files_only=True)
                self.bert_model = AutoModel.from_pretrained(DISTILBERT_MODEL_ID, local_files_only=True)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(DISTILBERT_MODEL_ID)
                self.bert_model = AutoModel.from_pretrained(DISTILBERT_MODEL_ID)

            self.bert_model.to(self.bert_device)
            self.bert_model.eval()
        except Exception as exc:
            self.load_errors["distilbert"] = f"Failed to initialize DistilBERT: {exc}"

    @property
    def loaded_models(self) -> List[str]:
        loaded = list(self.bundles.keys())
        if self.smile is not None:
            loaded.append("opensmile")
        if self.whisper_model is not None:
            loaded.append("faster_whisper")
        if self.tokenizer is not None and self.bert_model is not None:
            loaded.append("distilbert")
        return loaded

    @property
    def missing_artifacts(self) -> List[str]:
        missing: List[str] = []
        if not self.manifest:
            missing.append("manifest.json")
        for key in EXPECTED_JOBLIB_KEYS:
            if key not in self.bundles:
                missing.append(key)
        if self.smile is None:
            missing.append("opensmile")
        if self.whisper_model is None:
            missing.append("faster_whisper")
        if self.tokenizer is None or self.bert_model is None:
            missing.append("distilbert")
        return missing

    @property
    def is_ready(self) -> bool:
        return len(self.missing_artifacts) == 0 and len(self.load_errors) == 0

    def get_bundle(self, key: str) -> Any:
        if key not in self.bundles:
            raise KeyError(f"Model bundle '{key}' is not loaded")
        return self.bundles[key]

    def get_threshold(self, key: str, default: float = 0.5) -> float:
        bundle = self.bundles.get(key)
        if isinstance(bundle, dict) and "tau" in bundle:
            return float(bundle["tau"])
        manifest_tau = self.manifest.get("models", {}).get(key, {}).get("tau")
        if manifest_tau is not None:
            return float(manifest_tau)
        return float(default)

    def health_summary(self) -> Dict[str, Any]:
        return {
            "ready": self.is_ready,
            "loaded_models": self.loaded_models,
            "missing_artifacts": self.missing_artifacts,
            "load_errors": self.load_errors,
            "manifest_phase": self.manifest.get("phase"),
            "test_pids_in_training": self.manifest.get("test_pids_in_training"),
            "bert_device": self.bert_device,
        }


def get_model_registry() -> ModelRegistry:
    return ModelRegistry()
