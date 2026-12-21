"""Unsupervised reconstruction models: MLP autoencoder and LSTM autoencoder.

Both models reconstruct token sequences and are trained with cross-entropy over
token positions (padding ignored). The per-sequence mean cross-entropy is the
reconstruction error used for anomaly detection.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class ReconstructionMixin:
    """Shared loss and per-sequence error computation."""

    def loss(self, logits: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Masked cross-entropy over token positions."""
        ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            x.reshape(-1),
            reduction="none",
        ).reshape_as(x)
        return (ce * mask).sum() / mask.sum().clamp(min=1)

    def sequence_errors(self, x: torch.Tensor) -> np.ndarray:
        """Return one reconstruction error per input sequence."""
        self.eval()  # type: ignore[attr-defined]
        with torch.no_grad():
            logits, mask = self(x)  # type: ignore[operator]
            ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                x.reshape(-1),
                reduction="none",
            ).reshape_as(x)
            errors = (ce * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return errors.cpu().numpy().astype(float)


class LogAutoencoder(ReconstructionMixin, nn.Module):
    """Embedding + dense bottleneck autoencoder for fixed-length sequences."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        emb_dim: int = 16,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.emb_dim = emb_dim
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.encoder = nn.Sequential(
            nn.Linear(seq_len * emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, seq_len * emb_dim),
            nn.ReLU(),
        )
        self.head = nn.Linear(emb_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = x != self.pad_idx
        embedded = self.embedding(x)
        latent = self.encoder(embedded.reshape(embedded.size(0), -1))
        decoded = self.decoder(latent).reshape(embedded.size(0), self.seq_len, self.emb_dim)
        return self.head(decoded), mask


class LogLSTMAutoencoder(ReconstructionMixin, nn.Module):
    """LSTM encoder-decoder alternative for the same reconstruction task."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        emb_dim: int = 16,
        latent_dim: int = 16,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.encoder_lstm = nn.LSTM(emb_dim, latent_dim, batch_first=True)
        self.decoder_lstm = nn.LSTM(latent_dim, latent_dim, batch_first=True)
        self.head = nn.Linear(latent_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = x != self.pad_idx
        embedded = self.embedding(x)
        _, (hidden, cell) = self.encoder_lstm(embedded)
        repeated = hidden.transpose(0, 1).repeat(1, self.seq_len, 1)
        decoded, _ = self.decoder_lstm(repeated, (hidden, cell))
        return self.head(decoded), mask


def build_model(cfg: Config, vocab_size: int) -> nn.Module:
    """Factory used by both training and evaluation stages."""
    if cfg.model_type == "autoencoder":
        return LogAutoencoder(
            vocab_size=vocab_size,
            seq_len=cfg.window_size,
            emb_dim=cfg.emb_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
        )
    if cfg.model_type == "lstm":
        return LogLSTMAutoencoder(
            vocab_size=vocab_size,
            seq_len=cfg.window_size,
            emb_dim=cfg.emb_dim,
            latent_dim=cfg.latent_dim,
        )
    raise ValueError(f"Unknown model_type: {cfg.model_type}")
