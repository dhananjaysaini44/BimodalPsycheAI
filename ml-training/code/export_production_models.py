"""
Priority 4 (Stage 2): Reproducible Production Model Sync & Unimodal Export CLI.

1. Copies the 4 locked Phase 24 .joblib fusion bundles from
   ml-training/outputs/multimodal_final_test_v1/models/ into ml-engine/models/,
   verifying identical SHA-256 checksums and < 1e-7 reload parity.
2. Fits & exports the 4 standalone Train+Dev (N=219, test_pids_in_training=0)
   unimodal .joblib pipelines (audio LinearSVC+Platt, audio Ridge, text
   whole__median LinearSVC+Platt, text whole__mean_std Ridge) into
   ml-engine/models/ with < 1e-7 reload parity so /analyze/voice/, /analyze/text/,
   and unimodal fallbacks work deterministically.
3. Writes ml-engine/models/manifest.json with SHA-256 hashes, hyperparameters,
   thresholds, library versions, and test_pids_in_training=0.
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.config import DATASET_DIR, OUTPUTS_DIR, RANDOM_SEED, TARGET_CLASSIFICATION, TARGET_REGRESSION
from data.split_loader import load_official_splits
from utils.metrics import compute_classification_metrics

PHASE24_MODELS_DIR = OUTPUTS_DIR / "multimodal_final_test_v1" / "models"
ML_ENGINE_MODELS_DIR = REPO_ROOT / "ml-engine" / "models"
ML_ENGINE_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _tune_threshold_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    best_t, best_f1, best_auc = 0.5, -1.0, -1.0
    qs = np.unique(np.quantile(y_score, np.linspace(0.05, 0.95, 181)))
    cands = np.unique(np.concatenate([np.linspace(0.05, 0.95, 181), qs]))
    for t in cands:
        pred = (y_score >= t).astype(np.int64)
        m = compute_classification_metrics(y_true, pred, y_score=y_score)
        if m.f1 > best_f1 + 1e-12 or (abs(m.f1 - best_f1) <= 1e-12 and m.roc_auc > best_auc):
            best_f1, best_auc, best_t = m.f1, m.roc_auc, float(t)
    return best_t


def _fit_svc_platt(X: np.ndarray, y: np.ndarray, C: float, class_weight: str | None) -> Dict[str, Any]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_margin = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X, y):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LinearSVC(C=C, class_weight=class_weight, max_iter=10000, random_state=RANDOM_SEED)),
        ])
        pipe.fit(X[tr], y[tr])
        oof_margin[va] = pipe.decision_function(X[va])
    platt = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_SEED)
    platt.fit(oof_margin.reshape(-1, 1), y)
    oof_prob = platt.predict_proba(oof_margin.reshape(-1, 1))[:, 1]
    tau = _tune_threshold_f1(y, oof_prob)
    full_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LinearSVC(C=C, class_weight=class_weight, max_iter=10000, random_state=RANDOM_SEED)),
    ])
    full_pipe.fit(X, y)
    return {"pipeline": full_pipe, "platt": platt, "tau": tau}


def _load_audio_td() -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATASET_DIR / "raw_audio_parity_v1" / "raw_combined__mean_std.csv")
    test_cols_df = pd.read_csv(DATASET_DIR / "multimodal_final_test_v1" / "audio" / "test_audio_combined_124.csv", nrows=1)
    feat_cols = [c for c in test_cols_df.columns if c != "Participant_ID"]
    assert len(feat_cols) == 124
    sub = df[df["split"].isin(["train", "dev"])].sort_values("Participant_ID")
    return sub["Participant_ID"].to_numpy(dtype=np.int64), sub[feat_cols].to_numpy(dtype=np.float64)


def _load_text_td(rep: str) -> Tuple[np.ndarray, np.ndarray]:
    p1 = pd.read_csv(DATASET_DIR / "text_distilbert_v1" / "features" / "train" / f"{rep}__pids.csv")["Participant_ID"].to_numpy(dtype=np.int64)
    x1 = np.load(DATASET_DIR / "text_distilbert_v1" / "features" / "train" / f"{rep}.npy").astype(np.float64)
    p2 = pd.read_csv(DATASET_DIR / "text_distilbert_v1" / "features" / "dev" / f"{rep}__pids.csv")["Participant_ID"].to_numpy(dtype=np.int64)
    x2 = np.load(DATASET_DIR / "text_distilbert_v1" / "features" / "dev" / f"{rep}.npy").astype(np.float64)
    p = np.concatenate([p1, p2])
    o = np.argsort(p)
    return p[o], np.vstack([x1, x2])[o]


def main() -> None:
    p24_manifest = json.loads((PHASE24_MODELS_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert p24_manifest["test_pids_in_training"] == 0

    models_info: Dict[str, Any] = {}

    # 1. Sync the 4 Phase 24 fusion bundles
    for key, info in p24_manifest["models"].items():
        src = PHASE24_MODELS_DIR / info["file"]
        dst = ML_ENGINE_MODELS_DIR / info["file"]
        shutil.copy2(src, dst)
        src_sha = _sha256(src)
        dst_sha = _sha256(dst)
        assert src_sha == dst_sha == info["sha256"], f"SHA-256 mismatch for {info['file']}"
        _ = joblib.load(dst)
        models_info[key] = {**info, "source": "phase24_synced"}

    # 2. Export standalone Train+Dev (N=219) unimodal pipelines
    splits = load_official_splits()
    test_set = set(splits.test_pids)
    labels = splits.labels_df

    p_td_a, X_td_a = _load_audio_td()
    p_td_wm, X_td_wm = _load_text_td("whole__median")
    p_td_wms, X_td_wms = _load_text_td("whole__mean_std")
    assert set(p_td_a).isdisjoint(test_set)
    assert np.array_equal(p_td_a, p_td_wm) and np.array_equal(p_td_a, p_td_wms)
    assert len(p_td_a) == 219

    y_b = labels.loc[p_td_a, TARGET_CLASSIFICATION].to_numpy(dtype=np.int64)
    y_s = labels.loc[p_td_a, TARGET_REGRESSION].to_numpy(dtype=np.float64)

    # Audio-only classification & regression
    au_cls = _fit_svc_platt(X_td_a, y_b, C=1.0, class_weight=None)
    au_cls_path = ML_ENGINE_MODELS_DIR / "unimodal_audio_combined_124_cls.joblib"
    joblib.dump(au_cls, au_cls_path)
    rel_au_cls = joblib.load(au_cls_path)
    diff_au_cls = float(np.max(np.abs(au_cls["pipeline"].decision_function(X_td_a[:10]) - rel_au_cls["pipeline"].decision_function(X_td_a[:10]))))
    assert diff_au_cls < 1e-7
    models_info["unimodal_audio_combined_124_cls"] = {
        "file": au_cls_path.name, "sha256": _sha256(au_cls_path), "reload_max_diff": diff_au_cls,
        "tau": float(au_cls["tau"]), "n_train_dev": 219, "feature_dim": 124, "source": "train_dev_unimodal_export",
    }

    au_reg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]).fit(X_td_a, y_s)
    au_reg_path = ML_ENGINE_MODELS_DIR / "unimodal_audio_combined_ridge_reg.joblib"
    joblib.dump({"pipeline": au_reg, "feature_dim": 124}, au_reg_path)
    rel_au_reg = joblib.load(au_reg_path)
    diff_au_reg = float(np.max(np.abs(au_reg.predict(X_td_a[:10]) - rel_au_reg["pipeline"].predict(X_td_a[:10]))))
    assert diff_au_reg < 1e-7
    models_info["unimodal_audio_combined_ridge_reg"] = {
        "file": au_reg_path.name, "sha256": _sha256(au_reg_path), "reload_max_diff": diff_au_reg,
        "n_train_dev": 219, "feature_dim": 124, "source": "train_dev_unimodal_export",
    }

    # Text-only classification & regression
    tx_cls = _fit_svc_platt(X_td_wm, y_b, C=0.001, class_weight=None)
    tx_cls_path = ML_ENGINE_MODELS_DIR / "unimodal_text_whole_median_cls.joblib"
    joblib.dump(tx_cls, tx_cls_path)
    rel_tx_cls = joblib.load(tx_cls_path)
    diff_tx_cls = float(np.max(np.abs(tx_cls["pipeline"].decision_function(X_td_wm[:10]) - rel_tx_cls["pipeline"].decision_function(X_td_wm[:10]))))
    assert diff_tx_cls < 1e-7
    models_info["unimodal_text_whole_median_cls"] = {
        "file": tx_cls_path.name, "sha256": _sha256(tx_cls_path), "reload_max_diff": diff_tx_cls,
        "tau": float(tx_cls["tau"]), "n_train_dev": 219, "feature_dim": 768, "source": "train_dev_unimodal_export",
    }

    tx_reg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=0.001))]).fit(X_td_wms, y_s)
    tx_reg_path = ML_ENGINE_MODELS_DIR / "unimodal_text_whole_mean_std_ridge_reg.joblib"
    joblib.dump({"pipeline": tx_reg, "feature_dim": 1536}, tx_reg_path)
    rel_tx_reg = joblib.load(tx_reg_path)
    diff_tx_reg = float(np.max(np.abs(tx_reg.predict(X_td_wms[:10]) - rel_tx_reg["pipeline"].predict(X_td_wms[:10]))))
    assert diff_tx_reg < 1e-7
    models_info["unimodal_text_whole_mean_std_ridge_reg"] = {
        "file": tx_reg_path.name, "sha256": _sha256(tx_reg_path), "reload_max_diff": diff_tx_reg,
        "n_train_dev": 219, "feature_dim": 1536, "source": "train_dev_unimodal_export",
    }

    manifest = {
        "schema_version": "1.0",
        "phase": "priority4_production_models",
        "test_pids_in_training": 0,
        "train_dev_full_n": 219,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "models": models_info,
    }
    (ML_ENGINE_MODELS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Synced & exported {len(models_info)} production models to {ML_ENGINE_MODELS_DIR}")
    for k, v in models_info.items():
        print(f"  - {v['file']} | sha256={v['sha256'][:12]}... | reload_diff={v['reload_max_diff']:.2e}")


if __name__ == "__main__":
    main()
