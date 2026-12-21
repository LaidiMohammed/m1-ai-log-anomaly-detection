"""Training stage: fit the reconstruction model on REAL Normal blocks only.

LEAKAGE GUARD: this module never reads ``bundle.y`` (real block labels) or
``bundle.y_proxy`` (secondary weak signal). Only the pre-computed index arrays
``train_normal_idx`` and ``val_normal_idx`` are used; they contain Normal
blocks only by construction during the ``prepare`` stage. The detection
threshold is calibrated on Normal validation blocks exclusively.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import Config
from .data_loader import load_bundle
from .model import build_model


def _plot_history(cfg: Config, history: list[dict]) -> None:
    """Best-effort training-curve plot (never fails the pipeline)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = [item["epoch"] for item in history]
        plt.figure(figsize=(7, 4))
        plt.plot(epochs, [item["train_loss"] for item in history], label="train loss")
        plt.plot(epochs, [item["val_normal_error"] for item in history], label="val normal error")
        plt.xlabel("epoch")
        plt.ylabel("value")
        plt.title("Autoencoder training (normal windows only)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(cfg.artifact("training_curve.png"), dpi=120)
        plt.close()
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"[warn] training curve skipped: {exc}")


def train(cfg: Config) -> None:
    """Train and calibrate the threshold. Stage: ``train``."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    bundle = load_bundle(cfg)

    # ASSERTION (no label leakage): only the normal-only index arrays are used
    # below. bundle.y and bundle.y_proxy are deliberately NOT referenced here,
    # neither for training nor for threshold fitting.
    assert isinstance(bundle.train_normal_idx, np.ndarray)
    assert isinstance(bundle.val_normal_idx, np.ndarray)

    device = torch.device(
        cfg.device if cfg.device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    model = build_model(cfg, bundle.vocab_size).to(device)

    normal_train = torch.as_tensor(bundle.X[bundle.train_normal_idx], dtype=torch.long)
    normal_val = torch.as_tensor(bundle.X[bundle.val_normal_idx], dtype=torch.long)
    loader = DataLoader(
        TensorDataset(normal_train), batch_size=cfg.batch_size, shuffle=True
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    print(
        f"[train] model={cfg.model_type} device={device} "
        f"REAL-Normal train blocks={len(normal_train)} "
        f"REAL-Normal val blocks={len(normal_val)} (no labels read)"
    )
    history: list[dict] = []
    best_val = float("inf")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, mask = model(batch)
            loss = model.loss(logits, batch, mask)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1

        mean_loss = total_loss / max(n_batches, 1)
        val_errors = model.sequence_errors(normal_val.to(device))
        val_error = float(np.mean(val_errors))
        history.append({
            "epoch": epoch,
            "train_loss": round(mean_loss, 6),
            "val_normal_error": round(val_error, 6),
        })
        if val_error < best_val:
            best_val = val_error
            torch.save(model.state_dict(), cfg.model_path)
        print(
            f"[train] epoch {epoch:3d}/{cfg.epochs} | loss={mean_loss:.4f} "
            f"| val_normal_error={val_error:.4f}"
        )

    # Reload best weights before threshold calibration and evaluation.
    model.load_state_dict(torch.load(cfg.model_path, map_location=device))
    model.to(device)
    val_errors = model.sequence_errors(normal_val.to(device))
    threshold = float(np.quantile(val_errors, cfg.threshold_quantile))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.artifact("model_config.json")).write_text(
        json.dumps({
            "model_type": cfg.model_type,
            "vocab_size": bundle.vocab_size,
            "window_size": cfg.window_size,
            "emb_dim": cfg.emb_dim,
            "hidden_dim": cfg.hidden_dim,
            "latent_dim": cfg.latent_dim,
            "seed": cfg.seed,
        }, indent=2),
        encoding="utf-8",
    )
    (cfg.artifact("train_history.json")).write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    threshold_info = {
        "method": "quantile_of_reconstruction_errors_on_normal_validation_windows",
        "quantile": cfg.threshold_quantile,
        "value": threshold,
        "validation_normal_windows": int(len(val_errors)),
        "validation_mean_error": float(np.mean(val_errors)),
        "validation_std_error": float(np.std(val_errors)),
        "label_leakage": "none — validation contains only normal windows; test labels unused",
    }
    (cfg.artifact("threshold.json")).write_text(
        json.dumps(threshold_info, indent=2), encoding="utf-8"
    )
    _plot_history(cfg, history)
    print(f"[train] best val normal error={best_val:.4f} | threshold={threshold:.4f}")
    print(f"[train] artifacts written to {cfg.output_dir}")
