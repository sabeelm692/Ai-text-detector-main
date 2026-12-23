"""Lightweight stylometric features for Human vs. AI prose detection.

Computes 8 interpretable statistical features (length, word length, sentence
burstiness, lexical diversity, and punctuation rates) plus JSON-serializable
z-score scaling fit strictly on the training split.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np

FEATURE_NAMES: list[str] = [
    "log1p_char_len",
    "word_count",
    "avg_word_len",
    "avg_sent_len",
    "sent_len_std",
    "type_token_ratio",
    "punct_per_char",
    "comma_per_word",
]

_WORD_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")
_PUNCT_RE = re.compile(r"[,.;:!?\"'()\-\u2014]")


def extract_stylometry_one(text: str) -> list[float]:
    """Compute the 8 stylometric features for a single document."""
    char_len = max(len(text), 1)
    words = _WORD_RE.findall(text)
    word_count = len(words)

    if word_count == 0:
        return [float(np.log1p(char_len)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    avg_word_len = sum(len(w) for w in words) / word_count
    unique_words = len({w.lower() for w in words})
    ttr = unique_words / word_count

    sent_chunks = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    if sent_chunks:
        sent_lens = [len(_WORD_RE.findall(s)) for s in sent_chunks]
        sent_lens = [n for n in sent_lens if n > 0] or [word_count]
    else:
        sent_lens = [word_count]

    avg_sent_len = float(np.mean(sent_lens))
    sent_len_std = float(np.std(sent_lens))  # Burstiness across sentences

    punct_count = len(_PUNCT_RE.findall(text))
    comma_count = text.count(",")

    return [
        float(np.log1p(char_len)),
        float(word_count),
        float(avg_word_len),
        avg_sent_len,
        sent_len_std,
        float(ttr),
        float(punct_count / char_len),
        float(comma_count / word_count),
    ]


def extract_stylometry_batch(texts: Sequence[str]) -> np.ndarray:
    """Return float32 matrix of shape (N, 8) for a sequence of documents."""
    rows = [extract_stylometry_one(t) for t in texts]
    return np.asarray(rows, dtype=np.float32)


def fit_style_scaler(train_feats: np.ndarray) -> dict[str, object]:
    """Fit mean and std on training features only (prevents data leakage)."""
    mean = train_feats.mean(axis=0)
    std = train_feats.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {
        "feature_names": FEATURE_NAMES,
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
    }


def transform_style(feats: np.ndarray, scaler: dict[str, object]) -> np.ndarray:
    """Apply saved z-score scaler stats to (N, 8) stylometric features."""
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    return ((feats - mean) / std).astype(np.float32)


def save_scaler(scaler: dict[str, object], path: str | Path) -> None:
    """Write scaler stats JSON to disk."""
    Path(path).write_text(json.dumps(scaler, indent=2), encoding="utf-8")


def load_scaler(path: str | Path) -> dict[str, object]:
    """Load scaler stats JSON from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
