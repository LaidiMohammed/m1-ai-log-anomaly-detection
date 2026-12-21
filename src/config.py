"""Central configuration for the reproducible HDFS_v1 log-anomaly pipeline.

Every hyperparameter, path and seed lives here so that README.md can document
the exact experimental setup. No label value is read during training or
threshold fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    """All tunable settings with CPU-friendly defaults."""

    # Reproducibility
    seed: int = 42

    # Paths — REAL block-level labels from HDFS_v1 preprocessed data
    data_file: Path = ROOT / "data" / "preprocessed" / "Event_traces.csv"
    label_file: Path = ROOT / "data" / "preprocessed" / "anomaly_label.csv"
    template_file: Path = ROOT / "data" / "preprocessed" / "HDFS.log_templates.csv"
    output_dir: Path = ROOT / "outputs"

    # Sequence construction (one window per block; no sliding needed)
    window_size: int = 20
    stride: int = 1  # kept for backward compatibility, unused for block traces
    truncate_mode: str = "first"  # "first" | "last" — which part of a long block to keep
    split_strategy: str = "random"  # "random" (seeded) or "chronological"
    train_frac: float = 0.60
    val_frac: float = 0.20
    max_train_windows: int | None = None  # None = use every normal training block

    # Model
    model_type: str = "autoencoder"  # "autoencoder" or "lstm"
    emb_dim: int = 16
    hidden_dim: int = 64
    latent_dim: int = 16
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    device: str = "cpu"

    # Detection
    threshold_quantile: float = 0.99  # fitted on NORMAL validation blocks only

    # Local LLM explanations (Ollama, 100% local)
    ollama_host: str = "http://127.0.0.1:11434"
    ollama_model: str = "deepseek-r1:8b"
    max_explanations: int = 3

    def __post_init__(self) -> None:
        self.data_file = Path(self.data_file)
        self.label_file = Path(self.label_file)
        self.template_file = Path(self.template_file)
        self.output_dir = Path(self.output_dir)
        if self.window_size < 2:
            raise ValueError("window_size must be >= 2")
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
        if self.truncate_mode not in {"first", "last"}:
            raise ValueError("truncate_mode must be 'first' or 'last'")
        if not 0.0 < self.train_frac < 1.0 or not 0.0 < self.val_frac < 1.0:
            raise ValueError("Split fractions must be in (0, 1)")
        if self.train_frac + self.val_frac >= 1.0:
            raise ValueError("train_frac + val_frac must be < 1.0")
        if self.max_train_windows is not None and self.max_train_windows < 1:
            raise ValueError("max_train_windows must be >= 1 or None")
        if not 0.0 < self.threshold_quantile < 1.0:
            raise ValueError("threshold_quantile must be in (0, 1)")
        if self.model_type not in {"autoencoder", "lstm"}:
            raise ValueError("model_type must be 'autoencoder' or 'lstm'")
        if self.split_strategy not in {"random", "chronological"}:
            raise ValueError("split_strategy must be 'random' or 'chronological'")

    def artifact(self, name: str) -> Path:
        """Return a path inside the output directory."""
        return self.output_dir / name

    @property
    def model_path(self) -> Path:
        """Path of the trained model weights."""
        return self.artifact(f"{self.model_type}_model.pt")
