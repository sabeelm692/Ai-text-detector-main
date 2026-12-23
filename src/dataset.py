"""Word-level vocabulary, PyTorch Dataset, and DataLoader helpers.

Vocabulary is built strictly on the training split with <PAD>=0 and <UNK>=1.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer keeping alphanumeric tokens and apostrophes."""
    return _TOKEN_RE.findall(text.lower())


def build_vocab(
    texts: Sequence[str],
    max_vocab: int = 20000,
    min_freq: int = 2,
) -> dict[str, int]:
    """Build word2idx mapping on training texts only."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update(tokenize(text))

    word2idx: dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for word, freq in counts.most_common():
        if freq < min_freq:
            break
        if len(word2idx) >= max_vocab:
            break
        word2idx[word] = len(word2idx)
    return word2idx


def encode_texts(
    texts: Sequence[str],
    word2idx: dict[str, int],
    max_len: int = 256,
) -> np.ndarray:
    """Convert documents to fixed-length int64 matrix of shape (N, max_len)."""
    encoded = np.full((len(texts), max_len), PAD_IDX, dtype=np.int64)
    for row_idx, text in enumerate(texts):
        tokens = tokenize(text)[:max_len]
        for col_idx, tok in enumerate(tokens):
            encoded[row_idx, col_idx] = word2idx.get(tok, UNK_IDX)
    return encoded


def save_vocab(word2idx: dict[str, int], path: str | Path) -> None:
    """Save vocabulary mapping to JSON."""
    Path(path).write_text(json.dumps(word2idx), encoding="utf-8")


def load_vocab(path: str | Path) -> dict[str, int]:
    """Load vocabulary mapping from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class AITextDataset(Dataset):
    """PyTorch Dataset returning (token_ids, style_features, label) per item.

    Shapes per sample:
        token_ids: torch.int64 of shape (max_len,)
        style_feats: torch.float32 of shape (8,)
        label: torch.float32 scalar ()  -- 1.0 for AI, 0.0 for Human
    """

    def __init__(
        self,
        token_ids: np.ndarray,
        style_feats: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        self.token_ids = torch.as_tensor(token_ids, dtype=torch.long)
        self.style_feats = torch.as_tensor(style_feats, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.token_ids[idx], self.style_feats[idx], self.labels[idx]


def make_dataloaders(
    train_ds: AITextDataset,
    val_ds: AITextDataset,
    test_ds: AITextDataset,
    batch_size: int = 64,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Create train (shuffled), validation, and test DataLoaders."""
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader
