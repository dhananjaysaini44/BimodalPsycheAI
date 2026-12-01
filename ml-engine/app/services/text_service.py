"""
Frozen DistilBERT Feature Extraction Service for BimodalPsycheAI.

Matches verified Phase 18B / Phase 22 parameters:
- Model: distilbert/distilbert-base-uncased (CPU, eval(), frozen)
- Sliding-window chunking: CHUNK_SIZE=250, STRIDE=190
- Attention-mask-aware mean pooling -> (K, 768) float32
- Representations:
  - K == 0: quality_status="empty_text"
  - K >= 1: whole__median (768-d), whole__mean_std (1536-d, safe zero-std for K == 1)
  - K >= 3: concat__mean (2304-d) via Chunk Rank Tertiles (early/middle/late)
- Privacy: Never logs raw participant transcripts.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)

DISTILBERT_MODEL_ID = "distilbert/distilbert-base-uncased"
CHUNK_SIZE = 250
STRIDE = 190
BATCH_SIZE = 32
MAX_SEQ_LENGTH = 512
EMBED_DIM = 768

_FORBIDDEN_TEXT_KEYS = frozenset({
    "prompt",
    "interviewer_text",
    "phq8_answers",
    "questionnaire_answers",
})


@dataclass
class TextFeatureResult:
    """Extracted DistilBERT chunk embeddings and session-level aggregations."""

    quality_status: str  # "ok" or "empty_text"
    num_chunks: int
    num_tokens: int
    chunk_embeddings: np.ndarray          # (K, 768) float32
    whole_median: Optional[np.ndarray]    # (768,) float32 or None if K == 0
    whole_mean_std: Optional[np.ndarray]  # (1536,) float32 or None if K == 0
    concat_mean: Optional[np.ndarray]     # (2304,) float32 or None if K < 3


def load_text_encoder(
    model_id: str = DISTILBERT_MODEL_ID,
    device: str = "cpu",
) -> Tuple[AutoTokenizer, AutoModel]:
    """Load frozen DistilBERT tokenizer and encoder on CPU in eval mode."""
    logger.info("Loading text encoder model=%s device=%s", model_id, device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        model = AutoModel.from_pretrained(model_id, local_files_only=True)
    except OSError:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id)

    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return tokenizer, model


def extract_participant_text(payload: Any) -> str:
    """
    Enforce participant-only text boundary.

    Accepts a raw string, Mapping, or object with `.text`, while strictly
    ignoring any prompt, interviewer_text, phq8_answers, or questionnaire_answers.
    """
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload.strip()

    if isinstance(payload, Mapping):
        present_forbidden = [k for k in _FORBIDDEN_TEXT_KEYS if k in payload and payload[k] is not None]
        if present_forbidden:
            logger.warning(
                "Ignored non-participant fields in text payload: %s",
                sorted(present_forbidden),
            )
        raw_text = payload.get("text", "")
        return "" if raw_text is None else str(raw_text).strip()

    if hasattr(payload, "text"):
        raw_text = getattr(payload, "text")
        return "" if raw_text is None else str(raw_text).strip()

    raise TypeError(f"Unsupported payload type for participant text extraction: {type(payload).__name__}")


def chunk_transcript(
    tokenizer: Any,
    text: str,
    chunk_size: int = CHUNK_SIZE,
    stride: int = STRIDE,
) -> Tuple[List[str], int]:
    """
    Deterministically divide transcript into token-bounded sliding-window chunks.

    Returns (chunk_texts, total_token_count). Returns ([], 0) for empty text.
    """
    if not text or not text.strip():
        return [], 0

    tokens = tokenizer.encode(text, add_special_tokens=False)
    n_tokens = len(tokens)
    if n_tokens == 0:
        return [], 0

    if n_tokens <= chunk_size:
        token_slices = [(0, n_tokens)]
    else:
        token_slices = []
        for start_idx in range(0, n_tokens, stride):
            end_idx = min(start_idx + chunk_size, n_tokens)
            token_slices.append((start_idx, end_idx))
            if end_idx == n_tokens:
                break

    chunk_texts = [
        tokenizer.decode(tokens[start_idx:end_idx], skip_special_tokens=True)
        for start_idx, end_idx in token_slices
    ]
    return chunk_texts, n_tokens


def encode_chunks_with_pooling(
    model: AutoModel,
    tokenizer: Any,
    chunks: List[str],
    batch_size: int = BATCH_SIZE,
    device: str = "cpu",
) -> np.ndarray:
    """Encode text chunks using attention-mask-aware mean pooling -> (K, 768) float32."""
    if not chunks:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)

    model.eval()
    all_embeddings: List[np.ndarray] = []

    for i in range(0, len(chunks), batch_size):
        batch_texts = chunks[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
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

    return np.vstack(all_embeddings).astype(np.float32)


def aggregate_mean(embeds: np.ndarray) -> np.ndarray:
    """Compute element-wise mean across chunks -> (D,) float32."""
    if len(embeds) == 0:
        raise ValueError("Cannot aggregate empty chunk array")
    return np.mean(embeds, axis=0).astype(np.float32)


def aggregate_median(embeds: np.ndarray) -> np.ndarray:
    """Compute element-wise median across chunks -> (768,) float32."""
    if len(embeds) == 0:
        raise ValueError("Cannot aggregate empty chunk array")
    return np.median(embeds, axis=0).astype(np.float32)


def aggregate_mean_std(embeds: np.ndarray) -> np.ndarray:
    """
    Concatenate element-wise mean and population std (ddof=0) -> (1536,) float32.

    Uses safe zero-std when K == 1 so single-chunk inputs never produce NaNs.
    """
    if len(embeds) == 0:
        raise ValueError("Cannot aggregate empty chunk array")
    mean_vec = np.mean(embeds, axis=0)
    if len(embeds) > 1:
        std_vec = np.std(embeds, axis=0, ddof=0)
    else:
        std_vec = np.zeros_like(mean_vec)
    return np.concatenate([mean_vec, std_vec], axis=0).astype(np.float32)


def aggregate_concat_tertile_mean(embeds: np.ndarray) -> Optional[np.ndarray]:
    """
    Compute 2,304-d concat__mean via Chunk Rank Tertiles (early/middle/late).

    Matches evaluate_distilbert_drift.py exactly; returns None when K < 3.
    """
    num_chunks = len(embeds)
    if num_chunks < 3:
        return None

    seg_indices: Dict[str, List[int]] = {"early": [], "middle": [], "late": []}
    for k in range(num_chunks):
        if k < num_chunks / 3.0:
            seg_indices["early"].append(k)
        elif k < 2.0 * num_chunks / 3.0:
            seg_indices["middle"].append(k)
        else:
            seg_indices["late"].append(k)

    if not all(seg_indices[s] for s in ("early", "middle", "late")):
        return None

    return np.concatenate(
        [
            aggregate_mean(embeds[seg_indices["early"]]),
            aggregate_mean(embeds[seg_indices["middle"]]),
            aggregate_mean(embeds[seg_indices["late"]]),
        ],
        axis=0,
    ).astype(np.float32)


def extract_text_features(
    tokenizer: Any,
    model: AutoModel,
    text: str,
    chunk_size: int = CHUNK_SIZE,
    stride: int = STRIDE,
    batch_size: int = BATCH_SIZE,
    device: str = "cpu",
) -> TextFeatureResult:
    """
    Run full Phase 18B/22 DistilBERT chunking, pooling, and aggregation on participant text.
    """
    clean_text = extract_participant_text(text)
    chunks, num_tokens = chunk_transcript(
        tokenizer=tokenizer,
        text=clean_text,
        chunk_size=chunk_size,
        stride=stride,
    )

    if not chunks:
        logger.info("Text feature extraction: status=empty_text num_tokens=0 num_chunks=0")
        return TextFeatureResult(
            quality_status="empty_text",
            num_chunks=0,
            num_tokens=0,
            chunk_embeddings=np.zeros((0, EMBED_DIM), dtype=np.float32),
            whole_median=None,
            whole_mean_std=None,
            concat_mean=None,
        )

    chunk_embeddings = encode_chunks_with_pooling(
        model=model,
        tokenizer=tokenizer,
        chunks=chunks,
        batch_size=batch_size,
        device=device,
    )

    whole_median = aggregate_median(chunk_embeddings)
    whole_mean_std = aggregate_mean_std(chunk_embeddings)
    concat_mean = aggregate_concat_tertile_mean(chunk_embeddings)

    logger.info(
        "Text feature extraction: status=ok num_tokens=%d num_chunks=%d has_concat_mean=%s",
        num_tokens,
        len(chunks),
        concat_mean is not None,
    )

    return TextFeatureResult(
        quality_status="ok",
        num_chunks=len(chunks),
        num_tokens=num_tokens,
        chunk_embeddings=chunk_embeddings,
        whole_median=whole_median,
        whole_mean_std=whole_mean_std,
        concat_mean=concat_mean,
    )
