"""Simple hybrid PyTorch CNN + stylometry classifier for AI text detection."""

from __future__ import annotations

import torch
import torch.nn as nn


class SimpleHybridTextCNN(nn.Module):
    """Dual-branch classifier combining a 1D text CNN with stylometric features.

    Tensor shape trace for batch size B, max_len L, embed_dim E, num_filters F, style_dim S=8:
        1. token_ids   : (B, L)       int64
        2. embedding   : (B, L, E)    float32
        3. permute     : (B, E, L)    channels-first for Conv1d
        4. conv1+relu  : (B, F, L)    local n-gram phrase detectors
        5. amax(dim=2) : (B, F)       global max pooling over sequence length
        6. style_proj  : (B, 16)      Linear(S, 16) + ReLU on 8 stylometry features
        7. cat         : (B, F + 16)  combined text + stylometry representation
        8. dropout     : (B, F + 16)
        9. classifier  : (B,)         raw logits for BCEWithLogitsLoss
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        num_filters: int = 64,
        kernel_size: int = 3,
        style_dim: int = 8,
        dropout: float = 0.3,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.conv1 = nn.Conv1d(
            in_channels=embed_dim,
            out_channels=num_filters,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        self.style_proj = nn.Linear(style_dim, 16)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(num_filters + 16, 1)

    def forward(self, token_ids: torch.Tensor, style_feats: torch.Tensor) -> torch.Tensor:
        x = self.embedding(token_ids)             # (B, L, E)
        x = x.permute(0, 2, 1)                    # (B, E, L)
        x = torch.relu(self.conv1(x))             # (B, F, L)
        x = x.amax(dim=2)                         # (B, F)

        s = torch.relu(self.style_proj(style_feats))  # (B, 16)
        h = torch.cat([x, s], dim=1)                  # (B, F + 16)
        h = self.dropout(h)                           # (B, F + 16)
        return self.classifier(h).squeeze(1)          # (B,)
