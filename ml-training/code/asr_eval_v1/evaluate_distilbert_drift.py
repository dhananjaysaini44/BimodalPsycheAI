"""
Phase 22: DistilBERT Reference-vs-ASR Drift Evaluation.

Evaluates frozen Phase 18B DistilBERT chunking, pooling, and downstream
Train-fitted linear models (LinearSVC & Ridge) on Dev ASR transcripts
(Whisper large-v3, N=56) vs Reference transcripts (E-DAIC).

Strict Rules:
- Read-only on all Phase 18B files and dev_asr_transcripts.csv.
- Strict Test Split Quarantine: zero Test IDs loaded or evaluated.
- Zero Dev tuning: exact Phase 18B Train-fitted models, scalers, hyperparams,
  and Train-OOF calibrated thresholds (tau*).
"""

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("Phase22_DistilBERT_Drift")

REPO_ROOT = Path(__file__).resolve().parents[3]
PHASE18B_DATASET_DIR = REPO_ROOT / "ml-training" / "dataset" / "text_distilbert_v1"
PHASE18B_FEATURES_DIR = PHASE18B_DATASET_DIR / "features"
PHASE18B_REPORT_PATH = (
    REPO_ROOT / "ml-training" / "outputs" / "text_distilbert_v1" / "reports" / "model_comparison_table.csv"
)
LABELS_DIR = REPO_ROOT / "ml-training" / "edaic-woz" / "labels"

ASR_DATASET_DIR = REPO_ROOT / "ml-training" / "dataset" / "asr_eval_v1"
ASR_TRANSCRIPTS_PATH = ASR_DATASET_DIR / "dev_asr_transcripts.csv"
ASR_FEATURES_DIR = ASR_DATASET_DIR / "distilbert_features" / "dev"
DRIFT_OUTPUT_DIR = REPO_ROOT / "ml-training" / "outputs" / "asr_eval_v1" / "drift"

MODEL_ID = "distilbert/distilbert-base-uncased"
CHUNK_SIZE = 250
STRIDE = 190
BATCH_SIZE = 32
RANDOM_SEED = 42
N_BOOTSTRAPS = 1000

# Exact Phase 18B optimal configurations from model_comparison_table.csv
TARGET_CLS_CONFIGS = [
    {"representation": "whole__median", "C": 0.001, "class_weight": None},
    {"representation": "concat__mean", "C": 0.001, "class_weight": "balanced"},
]
TARGET_REG_CONFIGS = [
    {"representation": "whole__mean_std", "alpha": 0.001},
    {"representation": "middle__mean", "alpha": 500.0},
]


def set_seed(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Phase 18B Exact Chunking, Pooling & Aggregation
# ---------------------------------------------------------------------------

def chunk_transcript(
    tokenizer: Any,
    text: str,
    participant_id: int,
    split: str,
    chunk_size: int = CHUNK_SIZE,
    stride: int = STRIDE,
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Deterministically divides transcript into token-bounded chunks (Phase 18B exact)."""
    tokens = tokenizer.encode(text, add_special_tokens=False)
    n_tokens = len(tokens)

    if n_tokens <= chunk_size:
        token_slices = [(0, n_tokens)]
    else:
        token_slices = []
        for start_idx in range(0, n_tokens, stride):
            end_idx = min(start_idx + chunk_size, n_tokens)
            token_slices.append((start_idx, end_idx))
            if end_idx == n_tokens:
                break

    chunk_texts = []
    chunk_metadata = []

    for chunk_idx, (start_idx, end_idx) in enumerate(token_slices):
        slice_tokens = tokens[start_idx:end_idx]
        chunk_text = tokenizer.decode(slice_tokens, skip_special_tokens=True)
        chunk_texts.append(chunk_text)
        chunk_metadata.append({
            "Participant_ID": participant_id,
            "split": split,
            "chunk_index": chunk_idx,
            "total_chunks_in_session": len(token_slices),
            "start_token": start_idx,
            "end_token": end_idx,
            "token_count": len(slice_tokens),
            "char_count": len(chunk_text),
            "word_count": len(chunk_text.split()),
        })

    return chunk_texts, chunk_metadata


def encode_chunks_with_pooling(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    chunks: List[str],
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Encodes chunks in batches using attention-mask-aware mean pooling (Phase 18B exact)."""
    model.eval()
    all_embeddings = []

    for i in range(0, len(chunks), batch_size):
        batch_texts = chunks[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            last_hidden_state = outputs.last_hidden_state  # (B, L, 768)
            attention_mask = inputs["attention_mask"]       # (B, L)
            mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
            sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = (sum_embeddings / sum_mask).cpu().numpy().astype(np.float32)
            all_embeddings.append(pooled)

    return np.vstack(all_embeddings)


def aggregate_mean(embeds: np.ndarray) -> np.ndarray:
    assert len(embeds) > 0, "Cannot aggregate empty chunk array"
    return np.mean(embeds, axis=0).astype(np.float32)


def aggregate_median(embeds: np.ndarray) -> np.ndarray:
    assert len(embeds) > 0, "Cannot aggregate empty chunk array"
    return np.median(embeds, axis=0).astype(np.float32)


def aggregate_mean_std(embeds: np.ndarray) -> np.ndarray:
    """Concatenates element-wise mean and standard deviation (ddof=0, matching Phase 18B segment_dataset.py)."""
    assert len(embeds) > 0, "Cannot aggregate empty chunk array"
    mean_vec = np.mean(embeds, axis=0)
    if len(embeds) > 1:
        std_vec = np.std(embeds, axis=0, ddof=0)
    else:
        std_vec = np.zeros_like(mean_vec)
    return np.concatenate([mean_vec, std_vec], axis=0).astype(np.float32)


def build_segment_assignments(df_meta: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Computes Chunk Rank Tertiles segment assignments (Phase 18B exact)."""
    df_enriched = df_meta.copy()
    df_enriched["midpoint_token"] = (df_enriched["start_token"] + df_enriched["end_token"]) / 2.0

    p_info = {}
    for pid, group in df_meta.groupby("Participant_ID"):
        p_info[pid] = {
            "split": group["split"].iloc[0],
            "total_chunks": len(group),
            "total_tokens": int(group["end_token"].max()),
        }

    seg_rank = []
    for _, row in df_enriched.iterrows():
        pid = row["Participant_ID"]
        k = row["chunk_index"]
        K = p_info[pid]["total_chunks"]
        if k < K / 3.0:
            seg_rank.append("early")
        elif k < 2.0 * K / 3.0:
            seg_rank.append("middle")
        else:
            seg_rank.append("late")

    df_enriched["segment_rank"] = seg_rank

    audits = []
    for pid in df_meta["Participant_ID"].drop_duplicates():
        p_chunks = df_enriched[df_enriched["Participant_ID"] == pid]
        m1_counts = p_chunks["segment_rank"].value_counts().to_dict()
        audits.append({
            "Participant_ID": int(pid),
            "split": p_info[pid]["split"],
            "total_chunks": p_info[pid]["total_chunks"],
            "total_tokens": p_info[pid]["total_tokens"],
            "rank_early_chunks": m1_counts.get("early", 0),
            "rank_middle_chunks": m1_counts.get("middle", 0),
            "rank_late_chunks": m1_counts.get("late", 0),
            "rank_has_all_three": int(all(m1_counts.get(s, 0) > 0 for s in ["early", "middle", "late"])),
        })

    return df_enriched, pd.DataFrame(audits)


def extract_and_build_asr_features(dev_pids_expected: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extracts ASR DistilBERT chunk embeddings and builds target Dev representation matrices."""
    ASR_FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    df_asr = pd.read_csv(ASR_TRANSCRIPTS_PATH).sort_values("Participant_ID").reset_index(drop=True)
    assert set(df_asr["split"].unique()) == {"dev"}, f"Unexpected splits in ASR CSV: {df_asr['split'].unique()}"
    assert np.array_equal(df_asr["Participant_ID"].values, dev_pids_expected), (
        "ASR Participant_IDs do not match official dev_split.csv!"
    )
    assert df_asr["asr_text"].isna().sum() == 0, "Found null asr_text!"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Loading {MODEL_ID} from local HF cache on device={device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_ID, local_files_only=True)
    model.to(device)
    model.eval()

    all_chunk_embeds = []
    all_chunk_meta = []
    t0 = time.time()

    for _, row in df_asr.iterrows():
        pid = int(row["Participant_ID"])
        text = str(row["asr_text"])
        chunk_texts, chunk_meta = chunk_transcript(
            tokenizer=tokenizer,
            text=text,
            participant_id=pid,
            split="dev",
            chunk_size=CHUNK_SIZE,
            stride=STRIDE,
        )
        chunk_embeds = encode_chunks_with_pooling(
            model=model,
            tokenizer=tokenizer,
            chunks=chunk_texts,
            batch_size=BATCH_SIZE,
            device=device,
        )
        all_chunk_embeds.append(chunk_embeds)
        all_chunk_meta.extend(chunk_meta)

    chunk_matrix = np.vstack(all_chunk_embeds).astype(np.float32)
    df_meta = pd.DataFrame(all_chunk_meta)
    assert np.all(np.isfinite(chunk_matrix)), "Non-finite values in ASR chunk embeddings!"
    assert len(chunk_matrix) == len(df_meta), "Chunk count mismatch!"
    logger.info(
        f"Extracted {len(chunk_matrix)} ASR chunks across N={len(df_asr)} Dev participants "
        f"in {time.time() - t0:.2f}s."
    )

    df_enriched, df_audit = build_segment_assignments(df_meta)

    # Save chunk embeddings and metadata
    np.save(ASR_DATASET_DIR / "distilbert_asr_chunk_embeddings.npy", chunk_matrix)
    df_meta.to_csv(ASR_DATASET_DIR / "distilbert_asr_chunk_metadata.csv", index=False)
    df_enriched.to_csv(ASR_DATASET_DIR / "distilbert_asr_chunk_metadata_enriched.csv", index=False)
    df_audit.to_csv(ASR_DATASET_DIR / "distilbert_asr_segment_audit.csv", index=False)

    # Build target representations
    rep_maps: Dict[str, Dict[int, np.ndarray]] = {
        "whole__median": {},
        "concat__mean": {},
        "whole__mean_std": {},
        "middle__mean": {},
    }

    for pid in dev_pids_expected:
        pid_int = int(pid)
        p_indices = df_enriched[df_enriched["Participant_ID"] == pid_int].index.values
        p_meta = df_enriched.loc[p_indices]
        p_embeds = chunk_matrix[p_indices]

        rep_maps["whole__median"][pid_int] = aggregate_median(p_embeds)
        rep_maps["whole__mean_std"][pid_int] = aggregate_mean_std(p_embeds)

        seg_embeds = {}
        for seg in ["early", "middle", "late"]:
            seg_idx = p_meta[p_meta["segment_rank"] == seg].index.values
            if len(seg_idx) > 0:
                local_idx = [np.where(p_indices == i)[0][0] for i in seg_idx]
                seg_embeds[seg] = p_embeds[local_idx]

        if "middle" in seg_embeds:
            rep_maps["middle__mean"][pid_int] = aggregate_mean(seg_embeds["middle"])

        if all(seg in seg_embeds for seg in ["early", "middle", "late"]):
            v_concat = np.concatenate([
                aggregate_mean(seg_embeds["early"]),
                aggregate_mean(seg_embeds["middle"]),
                aggregate_mean(seg_embeds["late"]),
            ], axis=0)
            rep_maps["concat__mean"][pid_int] = v_concat

    # Save matrices & pids
    asr_features: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    pd.DataFrame({"Participant_ID": dev_pids_expected}).to_csv(
        ASR_FEATURES_DIR / "all_participant_ids.csv", index=False
    )
    complete_pids = [int(p) for p in dev_pids_expected if int(p) in rep_maps["concat__mean"]]
    pd.DataFrame({"Participant_ID": complete_pids}).to_csv(
        ASR_FEATURES_DIR / "complete_cohort_participant_ids.csv", index=False
    )

    for rep_name, p_map in rep_maps.items():
        valid_pids = np.array([int(p) for p in dev_pids_expected if int(p) in p_map], dtype=int)
        mat = np.array([p_map[int(p)] for p in valid_pids], dtype=np.float32)
        assert np.all(np.isfinite(mat)), f"Non-finite values in ASR {rep_name}!"
        np.save(ASR_FEATURES_DIR / f"{rep_name}.npy", mat)
        pd.DataFrame({"Participant_ID": valid_pids}).to_csv(
            ASR_FEATURES_DIR / f"{rep_name}__pids.csv", index=False
        )
        asr_features[rep_name] = (mat, valid_pids)
        logger.info(f"Saved ASR feature '{rep_name}': shape={mat.shape}, N={len(valid_pids)}")

    return asr_features


# ---------------------------------------------------------------------------
# Metrics & Paired Bootstrap (Phase 18B Exact)
# ---------------------------------------------------------------------------

def concordance_correlation_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if len(y_true) == 0:
        return 0.0
    if np.array_equal(y_true, y_pred):
        return 1.0
    mean_true = float(np.mean(y_true))
    mean_pred = float(np.mean(y_pred))
    var_true = float(np.var(y_true, ddof=0))
    var_pred = float(np.var(y_pred, ddof=0))
    cov = float(np.mean((y_true - mean_true) * (y_pred - mean_pred)))
    denom = var_true + var_pred + (mean_true - mean_pred) ** 2
    return float(2.0 * cov / denom) if denom != 0.0 else 0.0


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> Dict[str, Any]:
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    if len(np.unique(y_true)) > 1:
        auc_val = float(roc_auc_score(y_true, y_score))
        ap_val = float(average_precision_score(y_true, y_score))
    else:
        auc_val = 0.5
        ap_val = float(np.mean(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    return {
        "f1": f1,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "roc_auc": auc_val,
        "pr_auc": ap_val,
        "precision": prec,
        "recall": rec,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": f"{tn}/{fp}/{fn}/{tp}",
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    ccc = concordance_correlation_coefficient(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    var_t = float(np.var(y_true, ddof=0))
    var_p = float(np.var(y_pred, ddof=0))
    pearson_r = float(np.corrcoef(y_true, y_pred)[0, 1]) if (var_t > 0 and var_p > 0) else 0.0
    return {"ccc": ccc, "rmse": rmse, "mae": mae, "r2": r2, "pearson_r": pearson_r}


def paired_bootstrap_delta(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true: np.ndarray,
    y_asr: np.ndarray,
    y_ref: np.ndarray,
    is_classification: bool,
    n_bootstraps: int = N_BOOTSTRAPS,
    seed: int = RANDOM_SEED,
) -> Dict[str, float]:
    """Paired participant-level bootstrap difference: Delta = ASR - Reference."""
    assert len(y_true) == len(y_asr) == len(y_ref)
    n = len(y_true)
    rng = np.random.RandomState(seed)
    point_asr = float(metric_fn(y_true, y_asr))
    point_ref = float(metric_fn(y_true, y_ref))
    point_diff = point_asr - point_ref

    diffs = []
    for _ in range(n_bootstraps):
        idx = rng.randint(0, n, size=n)
        yt = y_true[idx]
        if is_classification and len(np.unique(yt)) < 2:
            continue
        val_asr = metric_fn(yt, y_asr[idx])
        val_ref = metric_fn(yt, y_ref[idx])
        if np.isfinite(val_asr) and np.isfinite(val_ref):
            diffs.append(val_asr - val_ref)

    diffs_arr = np.asarray(diffs, dtype=np.float64)
    return {
        "point_ref": point_ref,
        "point_asr": point_asr,
        "delta_asr_minus_ref": point_diff,
        "ci95_low": float(np.percentile(diffs_arr, 2.5)),
        "ci95_high": float(np.percentile(diffs_arr, 97.5)),
        "p_asr_gt_ref": float(np.mean(diffs_arr > 0)),
        "valid_bootstraps": int(len(diffs_arr)),
    }


# ---------------------------------------------------------------------------
# Phase 18B Train-Fitted Model Reconstruction & Verification
# ---------------------------------------------------------------------------

def fit_phase18b_svc(
    rep_name: str,
    opt_C: float,
    opt_cw: Any,
    train_cls_map: Dict[int, int],
) -> Tuple[StandardScaler, LinearSVC, float]:
    """Fits exact Phase 18B LinearSVC on Train and computes exact Train-OOF calibrated tau*."""
    X_train = np.load(PHASE18B_FEATURES_DIR / "train" / f"{rep_name}.npy")
    train_pids = pd.read_csv(PHASE18B_FEATURES_DIR / "train" / f"{rep_name}__pids.csv")["Participant_ID"].values
    y_train = np.array([train_cls_map[int(p)] for p in train_pids], dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    oof_scores = np.zeros(len(y_train), dtype=np.float64)
    for tr_idx, val_idx in skf.split(X_train, y_train):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_train[tr_idx])
        X_va = scaler.transform(X_train[val_idx])
        clf = LinearSVC(C=opt_C, class_weight=opt_cw, dual="auto", max_iter=5000, random_state=RANDOM_SEED)
        clf.fit(X_tr, y_train[tr_idx])
        oof_scores[val_idx] = clf.decision_function(X_va)

    min_s, max_s = np.percentile(oof_scores, 1.0), np.percentile(oof_scores, 99.0)
    candidates = np.linspace(min_s, max_s, 300)
    best_tau = 0.0
    best_f1 = -1.0
    for tau in candidates:
        f = f1_score(y_train, (oof_scores > tau).astype(int), pos_label=1, zero_division=0)
        if f > best_f1:
            best_f1 = f
            best_tau = float(tau)

    scaler_full = StandardScaler()
    X_train_scaled = scaler_full.fit_transform(X_train)
    clf_opt = LinearSVC(C=opt_C, class_weight=opt_cw, dual="auto", max_iter=5000, random_state=RANDOM_SEED)
    clf_opt.fit(X_train_scaled, y_train)
    return scaler_full, clf_opt, best_tau


def fit_phase18b_ridge(
    rep_name: str,
    opt_alpha: float,
    train_reg_map: Dict[int, float],
) -> Tuple[StandardScaler, Ridge]:
    """Fits exact Phase 18B Ridge regression on Train."""
    X_train = np.load(PHASE18B_FEATURES_DIR / "train" / f"{rep_name}.npy")
    train_pids = pd.read_csv(PHASE18B_FEATURES_DIR / "train" / f"{rep_name}__pids.csv")["Participant_ID"].values
    y_train = np.array([train_reg_map[int(p)] for p in train_pids], dtype=float)

    scaler_full = StandardScaler()
    X_train_scaled = scaler_full.fit_transform(X_train)
    reg_opt = Ridge(alpha=opt_alpha, solver="auto", random_state=RANDOM_SEED)
    reg_opt.fit(X_train_scaled, y_train)
    return scaler_full, reg_opt


def main() -> None:
    set_seed(RANDOM_SEED)
    DRIFT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load Train & Dev labels only (Test split is strictly quarantined)
    train_labels = pd.read_csv(LABELS_DIR / "train_split.csv").sort_values("Participant_ID")
    dev_labels = pd.read_csv(LABELS_DIR / "dev_split.csv").sort_values("Participant_ID")
    train_cls_map = dict(zip(train_labels["Participant_ID"], train_labels["PHQ_Binary"]))
    train_reg_map = dict(zip(train_labels["Participant_ID"], train_labels["PHQ_Score"]))
    dev_cls_map = dict(zip(dev_labels["Participant_ID"], dev_labels["PHQ_Binary"]))
    dev_reg_map = dict(zip(dev_labels["Participant_ID"], dev_labels["PHQ_Score"]))
    dev_pids_all = dev_labels["Participant_ID"].values.astype(int)

    # 1. Extract ASR DistilBERT chunk embeddings & build Dev segment matrices
    asr_features = extract_and_build_asr_features(dev_pids_all)

    # Load Phase 18B Reference Dev report for exact verification
    df_p18b = pd.read_csv(PHASE18B_REPORT_PATH)

    comparison_rows: List[Dict[str, Any]] = []
    bootstrap_rows: List[Dict[str, Any]] = []

    # 2. Classification Drift Evaluation
    for cfg in TARGET_CLS_CONFIGS:
        rep = cfg["representation"]
        scaler, clf, tau_star = fit_phase18b_svc(rep, cfg["C"], cfg["class_weight"], train_cls_map)

        X_ref = np.load(PHASE18B_FEATURES_DIR / "dev" / f"{rep}.npy")
        pids_ref = pd.read_csv(PHASE18B_FEATURES_DIR / "dev" / f"{rep}__pids.csv")["Participant_ID"].values.astype(int)
        y_ref_true = np.array([dev_cls_map[int(p)] for p in pids_ref], dtype=int)
        scores_ref = clf.decision_function(scaler.transform(X_ref))
        pred_ref = (scores_ref > tau_star).astype(int)
        m_ref = compute_classification_metrics(y_ref_true, pred_ref, scores_ref)

        # Verify exact match against Phase 18B
        p18b_row = df_p18b[(df_p18b["representation"] == rep) & (df_p18b["model"] == "LinearSVC")].iloc[0]
        assert np.isclose(m_ref["f1"], p18b_row["dev_f1"], atol=1e-10), (
            f"Ref F1 mismatch for {rep}: {m_ref['f1']} vs {p18b_row['dev_f1']}"
        )
        assert np.isclose(m_ref["roc_auc"], p18b_row["dev_roc_auc"], atol=1e-10), (
            f"Ref AUC mismatch for {rep}: {m_ref['roc_auc']} vs {p18b_row['dev_roc_auc']}"
        )
        logger.info(f"[VERIFIED] Reference {rep} LinearSVC matches Phase 18B exactly (F1={m_ref['f1']:.4f}).")

        X_asr, pids_asr = asr_features[rep]
        y_asr_true = np.array([dev_cls_map[int(p)] for p in pids_asr], dtype=int)
        scores_asr = clf.decision_function(scaler.transform(X_asr))
        pred_asr = (scores_asr > tau_star).astype(int)
        m_asr = compute_classification_metrics(y_asr_true, pred_asr, scores_asr)

        # Matched cohort alignment
        matched_pids = np.array(sorted(set(pids_ref).intersection(set(pids_asr))), dtype=int)
        ref_idx = {int(p): i for i, p in enumerate(pids_ref)}
        asr_idx = {int(p): i for i, p in enumerate(pids_asr)}
        r_sel = [ref_idx[int(p)] for p in matched_pids]
        a_sel = [asr_idx[int(p)] for p in matched_pids]

        y_m_true = y_ref_true[r_sel]
        pred_m_ref, scores_m_ref = pred_ref[r_sel], scores_ref[r_sel]
        pred_m_asr, scores_m_asr = pred_asr[a_sel], scores_asr[a_sel]

        agreement_rate = float(np.mean(pred_m_ref == pred_m_asr))
        mean_abs_score_shift = float(np.mean(np.abs(scores_m_ref - scores_m_asr)))

        # Save per-participant Dev prediction CSV
        df_pred = pd.DataFrame({
            "Participant_ID": matched_pids,
            "split": "dev",
            "representation": rep,
            "y_true": y_m_true,
            "y_pred_ref": pred_m_ref,
            "y_score_ref": scores_m_ref,
            "y_pred_asr": pred_m_asr,
            "y_score_asr": scores_m_asr,
            "pred_agree": (pred_m_ref == pred_m_asr).astype(int),
            "abs_score_shift": np.abs(scores_m_ref - scores_m_asr),
            "calibrated_tau": tau_star,
        })
        df_pred.to_csv(DRIFT_OUTPUT_DIR / f"dev_cls__{rep}__ref_vs_asr.csv", index=False)

        # Record full/native cohort rows + matched cohort if different
        cohorts = [("Reference", len(pids_ref), m_ref, agreement_rate, mean_abs_score_shift)]
        cohorts.append(("ASR", len(pids_asr), m_asr, agreement_rate, mean_abs_score_shift))
        if len(matched_pids) != len(pids_ref) or len(matched_pids) != len(pids_asr):
            m_ref_matched = compute_classification_metrics(y_m_true, pred_m_ref, scores_m_ref)
            m_asr_matched = compute_classification_metrics(y_m_true, pred_m_asr, scores_m_asr)
            cohorts.append(("Reference_Matched", len(matched_pids), m_ref_matched, agreement_rate, mean_abs_score_shift))
            cohorts.append(("ASR_Matched", len(matched_pids), m_asr_matched, agreement_rate, mean_abs_score_shift))

        for source_name, n_dev, m, agree, shift in cohorts:
            comparison_rows.append({
                "representation": rep,
                "task": "classification",
                "model": "LinearSVC",
                "source": source_name,
                "n_dev": n_dev,
                "hyperparams": f"C={cfg['C']}, class_weight={cfg['class_weight']}, tau={tau_star:.4f}",
                "f1": m["f1"],
                "balanced_accuracy": m["balanced_accuracy"],
                "roc_auc": m["roc_auc"],
                "precision": m["precision"],
                "recall": m["recall"],
                "confusion_matrix": m["confusion_matrix"],
                "binary_agreement_rate": agree,
                "ccc": np.nan,
                "rmse": np.nan,
                "mae": np.nan,
                "r2": np.nan,
                "pearson_r": np.nan,
                "mean_abs_pred_shift": shift,
            })

        # Paired bootstrap on matched cohort
        for metric_name, fn, use_scores in [
            ("f1", lambda yt, yp: float(f1_score(yt, yp, pos_label=1, zero_division=0)), False),
            ("balanced_accuracy", lambda yt, yp: float(balanced_accuracy_score(yt, yp)), False),
            ("roc_auc", lambda yt, ys: float(roc_auc_score(yt, ys)), True),
        ]:
            b_res = paired_bootstrap_delta(
                fn,
                y_m_true,
                scores_m_asr if use_scores else pred_m_asr,
                scores_m_ref if use_scores else pred_m_ref,
                is_classification=True,
            )
            bootstrap_rows.append({
                "representation": rep,
                "task": "classification",
                "model": "LinearSVC",
                "n_matched": len(matched_pids),
                "metric": metric_name,
                **b_res,
            })

    # 3. Regression Drift Evaluation
    for cfg in TARGET_REG_CONFIGS:
        rep = cfg["representation"]
        scaler, reg = fit_phase18b_ridge(rep, cfg["alpha"], train_reg_map)

        X_ref = np.load(PHASE18B_FEATURES_DIR / "dev" / f"{rep}.npy")
        pids_ref = pd.read_csv(PHASE18B_FEATURES_DIR / "dev" / f"{rep}__pids.csv")["Participant_ID"].values.astype(int)
        y_ref_true = np.array([dev_reg_map[int(p)] for p in pids_ref], dtype=float)
        pred_ref = reg.predict(scaler.transform(X_ref))
        m_ref = compute_regression_metrics(y_ref_true, pred_ref)

        p18b_row = df_p18b[(df_p18b["representation"] == rep) & (df_p18b["model"] == "Ridge")].iloc[0]
        assert np.isclose(m_ref["ccc"], p18b_row["dev_ccc"], atol=1e-10), (
            f"Ref CCC mismatch for {rep}: {m_ref['ccc']} vs {p18b_row['dev_ccc']}"
        )
        assert np.isclose(m_ref["rmse"], p18b_row["dev_rmse"], atol=1e-10), (
            f"Ref RMSE mismatch for {rep}: {m_ref['rmse']} vs {p18b_row['dev_rmse']}"
        )
        logger.info(f"[VERIFIED] Reference {rep} Ridge matches Phase 18B exactly (CCC={m_ref['ccc']:.4f}).")

        X_asr, pids_asr = asr_features[rep]
        y_asr_true = np.array([dev_reg_map[int(p)] for p in pids_asr], dtype=float)
        pred_asr = reg.predict(scaler.transform(X_asr))
        m_asr = compute_regression_metrics(y_asr_true, pred_asr)

        matched_pids = np.array(sorted(set(pids_ref).intersection(set(pids_asr))), dtype=int)
        ref_idx = {int(p): i for i, p in enumerate(pids_ref)}
        asr_idx = {int(p): i for i, p in enumerate(pids_asr)}
        r_sel = [ref_idx[int(p)] for p in matched_pids]
        a_sel = [asr_idx[int(p)] for p in matched_pids]

        y_m_true = y_ref_true[r_sel]
        pred_m_ref = pred_ref[r_sel]
        pred_m_asr = pred_asr[a_sel]
        mean_abs_shift = float(np.mean(np.abs(pred_m_ref - pred_m_asr)))

        df_pred = pd.DataFrame({
            "Participant_ID": matched_pids,
            "split": "dev",
            "representation": rep,
            "y_true": y_m_true,
            "y_hat_ref": pred_m_ref,
            "y_hat_asr": pred_m_asr,
            "abs_pred_shift": np.abs(pred_m_ref - pred_m_asr),
            "signed_shift_asr_minus_ref": pred_m_asr - pred_m_ref,
        })
        df_pred.to_csv(DRIFT_OUTPUT_DIR / f"dev_reg__{rep}__ref_vs_asr.csv", index=False)

        cohorts = [
            ("Reference", len(pids_ref), m_ref, mean_abs_shift),
            ("ASR", len(pids_asr), m_asr, mean_abs_shift),
        ]
        if len(matched_pids) != len(pids_ref) or len(matched_pids) != len(pids_asr):
            cohorts.append(("Reference_Matched", len(matched_pids), compute_regression_metrics(y_m_true, pred_m_ref), mean_abs_shift))
            cohorts.append(("ASR_Matched", len(matched_pids), compute_regression_metrics(y_m_true, pred_m_asr), mean_abs_shift))

        for source_name, n_dev, m, shift in cohorts:
            comparison_rows.append({
                "representation": rep,
                "task": "regression",
                "model": "Ridge",
                "source": source_name,
                "n_dev": n_dev,
                "hyperparams": f"alpha={cfg['alpha']}",
                "f1": np.nan,
                "balanced_accuracy": np.nan,
                "roc_auc": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "confusion_matrix": "",
                "binary_agreement_rate": np.nan,
                "ccc": m["ccc"],
                "rmse": m["rmse"],
                "mae": m["mae"],
                "r2": m["r2"],
                "pearson_r": m["pearson_r"],
                "mean_abs_pred_shift": shift,
            })

        for metric_name, fn in [
            ("ccc", concordance_correlation_coefficient),
            ("rmse", lambda yt, yp: float(np.sqrt(mean_squared_error(yt, yp)))),
            ("mae", lambda yt, yp: float(mean_absolute_error(yt, yp))),
            ("pearson_r", lambda yt, yp: float(np.corrcoef(yt, yp)[0, 1]) if np.var(yp, ddof=0) > 0 else 0.0),
        ]:
            b_res = paired_bootstrap_delta(fn, y_m_true, pred_m_asr, pred_m_ref, is_classification=False)
            bootstrap_rows.append({
                "representation": rep,
                "task": "regression",
                "model": "Ridge",
                "n_matched": len(matched_pids),
                "metric": metric_name,
                **b_res,
            })

    df_comp = pd.DataFrame(comparison_rows)
    df_boot = pd.DataFrame(bootstrap_rows)
    df_comp.to_csv(DRIFT_OUTPUT_DIR / "drift_comparison_table.csv", index=False)
    df_boot.to_csv(DRIFT_OUTPUT_DIR / "drift_bootstrap_ci.csv", index=False)

    # 4. Generate Markdown Drift Report
    write_drift_report(df_comp, df_boot)
    logger.info(f"Phase 22 DistilBERT drift evaluation complete. Outputs saved to {DRIFT_OUTPUT_DIR}")


def write_drift_report(df_comp: pd.DataFrame, df_boot: pd.DataFrame) -> None:
    df_audit = pd.read_csv(ASR_DATASET_DIR / "distilbert_asr_segment_audit.csv")
    n_asr_complete = int(df_audit["rank_has_all_three"].sum())
    n_asr_lt3 = int((df_audit["total_chunks"] < 3).sum())
    lt3_pids = df_audit[df_audit["total_chunks"] < 3]["Participant_ID"].tolist()

    lines = [
        "# Phase 22: DistilBERT Reference-vs-ASR Drift Evaluation Report",
        "",
        "## 1. Cohort & Chunking Coverage (Dev Split)",
        f"- **Total Dev Participants**: {len(df_audit)} (zero Test IDs loaded or evaluated)",
        f"- **ASR Complete-Segment Cohort (K >= 3)**: {n_asr_complete} / {len(df_audit)} "
        f"(K < 3: {n_asr_lt3}, Participant_IDs={lt3_pids})",
        "- **Reference Complete-Segment Cohort (Phase 18B)**: 54 / 56",
        "- **Note on `whole__mean_std`**: Phase 18B `segment_dataset.py` used `ddof=0` for chunk std; "
        "ASR features use the exact same `ddof=0` definition for strict consistency.",
        "",
        "## 2. Classification Drift (`PHQ_Binary >= 10`, LinearSVC)",
        "",
        "| Representation | Source | N | F1 | BalAcc | ROC-AUC | Prec | Rec | CM (TN/FP/FN/TP) | Agreement |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for _, r in df_comp[df_comp["task"] == "classification"].iterrows():
        lines.append(
            f"| `{r['representation']}` | {r['source']} | {int(r['n_dev'])} | "
            f"{r['f1']:.4f} | {r['balanced_accuracy']:.4f} | {r['roc_auc']:.4f} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['confusion_matrix']} | "
            f"{r['binary_agreement_rate']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Regression Drift (`PHQ_Score`, Ridge, unclipped)",
        "",
        "| Representation | Source | N | CCC | RMSE | MAE | R2 | Pearson r | Mean |Ref-ASR| |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for _, r in df_comp[df_comp["task"] == "regression"].iterrows():
        lines.append(
            f"| `{r['representation']}` | {r['source']} | {int(r['n_dev'])} | "
            f"{r['ccc']:.4f} | {r['rmse']:.4f} | {r['mae']:.4f} | "
            f"{r['r2']:.4f} | {r['pearson_r']:.4f} | {r['mean_abs_pred_shift']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Paired Participant-Level Bootstrap Differences (`Delta = ASR - Reference`, B=1,000, seed=42)",
        "",
        "| Representation | Task | N | Metric | Ref | ASR | Delta (ASR - Ref) | 95% CI | P(ASR > Ref) |",
        "|---|---|---:|---|---:|---:|---:|---|---:|",
    ])
    for _, r in df_boot.iterrows():
        lines.append(
            f"| `{r['representation']}` | {r['task']} | {int(r['n_matched'])} | {r['metric']} | "
            f"{r['point_ref']:.4f} | {r['point_asr']:.4f} | {r['delta_asr_minus_ref']:+.4f} | "
            f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] | {r['p_asr_gt_ref']:.3f} |"
        )

    (DRIFT_OUTPUT_DIR / "drift_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
