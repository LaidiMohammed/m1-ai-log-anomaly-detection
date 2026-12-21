"""Load HDFS_v1 block traces and REAL block-level anomaly labels.

Source files (public Loghub HDFS_v1 preprocessed dataset):
    Event_traces.csv       BlockId,Label,Type,Features,TimeInterval,Latency
    anomaly_label.csv      BlockId,Label  (Normal / Anomaly)  <- authoritative
    HDFS.log_templates.csv EventId,EventTemplate

One window is built per block from the ``Features`` field, which stores an
event-id sequence such as ``[E5,E22,E11,...]``. Sequences are truncated or
padded to ``cfg.window_size`` with PAD=0. Token ids follow the previous
convention: sorted EventId -> int starting at 1, token 0 reserved for PAD.

Label semantics:
    y       = REAL block-level label from anomaly_label.csv (0 Normal / 1 Anomaly)
    y_proxy = optional weak signal only (a kept event template contains
              "Exception" or "WARN"). It is NEVER used for training or
              threshold fitting; it exists only for a secondary comparison.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from .config import Config

PAD_TOKEN = 0
PROXY_MARKERS = ("exception", "warn")


@dataclass
class DatasetBundle:
    """Prepared arrays and normal-only split indices for the experiment."""

    X: np.ndarray                 # (n_blocks, window_size) token ids
    y: np.ndarray                 # REAL labels: 0 Normal, 1 Anomaly
    y_proxy: np.ndarray           # secondary weak signal, comparison only
    block_ids: np.ndarray         # BlockId strings
    train_normal_idx: np.ndarray  # ONLY real Normal blocks -> training
    val_normal_idx: np.ndarray    # ONLY real Normal blocks -> threshold
    test_idx: np.ndarray          # mixed Normal + Anomaly -> evaluation only
    train_idx: np.ndarray         # alias of train_normal_idx (backward compat)
    vocab_size: int
    token_map: Dict[str, int]     # EventId -> token id (>= 1)
    id_to_event: Dict[int, str]   # token id -> EventId
    event_templates: Dict[str, str]
    metadata: Dict[str, object]


def load_labels(path: Path) -> Dict[str, int]:
    """Return {BlockId: 0 for Normal, 1 for Anomaly} from anomaly_label.csv."""
    labels: Dict[str, int] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        bid_col, label_col = header.index("BlockId"), header.index("Label")
        for row in reader:
            if len(row) <= max(bid_col, label_col):
                continue
            value = row[label_col].strip().lower()
            if value in {"normal", "0", "success"}:
                labels[row[bid_col].strip()] = 0
            elif value in {"anomaly", "1", "fail"}:
                labels[row[bid_col].strip()] = 1
            else:
                raise ValueError(f"Unknown label value '{value}' in {path}")
    if not labels:
        raise ValueError(f"No labels loaded from {path}")
    return labels


def load_templates(path: Path) -> Dict[str, str]:
    """Return {EventId: EventTemplate} from HDFS.log_templates.csv."""
    templates: Dict[str, str] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        id_col, tpl_col = header.index("EventId"), header.index("EventTemplate")
        for row in reader:
            if len(row) <= max(id_col, tpl_col):
                continue
            templates[row[id_col].strip()] = row[tpl_col]
    if not templates:
        raise ValueError(f"No templates loaded from {path}")
    return templates


def load_traces(path: Path) -> List[tuple[str, str, str]]:
    """Load (BlockId, trace Label, Features) tuples from Event_traces.csv."""
    rows: List[tuple[str, str, str]] = []
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        required = {"BlockId", "Label", "Features"}
        missing = required - set(header)
        if missing:
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        bid_col, label_col, feat_col = (
            header.index("BlockId"), header.index("Label"), header.index("Features")
        )
        for row in reader:
            if len(row) <= max(bid_col, label_col, feat_col):
                continue
            rows.append((row[bid_col].strip(), row[label_col].strip(), row[feat_col]))
    if not rows:
        raise ValueError(f"No traces loaded from {path}")
    return rows


def parse_features(value: str) -> List[str]:
    """Parse '[E5,E22,E11]' into ['E5', 'E22', 'E11']."""
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return [item.strip() for item in text.split(",") if item.strip()]


def build_token_map(templates: Dict[str, str]) -> Dict[str, int]:
    """Sorted EventId -> token id, token 0 reserved for PAD."""
    return {event: index + 1 for index, event in enumerate(sorted(templates))}


def build_block_windows(
    rows: List[tuple[str, str, str]],
    labels: Dict[str, int],
    templates: Dict[str, str],
    window_size: int,
    truncate_mode: str = "first",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int], Dict[str, object]]:
    """Build one padded/truncated window per labelled block."""
    token_map = build_token_map(templates)
    capacity = len(rows)
    X = np.zeros((capacity, window_size), dtype=np.int16)
    y = np.zeros(capacity, dtype=np.int8)
    y_proxy = np.zeros(capacity, dtype=np.int8)
    block_ids: List[str] = []
    stats = {
        "skipped_unlabeled": 0,
        "trace_label_mismatch": 0,
        "truncated_windows": 0,
        "padded_windows": 0,
    }

    for block_id, trace_label, features in rows:
        real_label = labels.get(block_id)
        if real_label is None:
            stats["skipped_unlabeled"] += 1
            continue

        # Consistency check only; anomaly_label.csv remains authoritative.
        # Event_traces.csv uses Success/Fail, anomaly_label.csv uses Normal/Anomaly.
        trace_value = trace_label.strip().lower()
        if trace_value in {"success", "normal", "0"}:
            trace_binary = 0
        elif trace_value in {"fail", "anomaly", "1"}:
            trace_binary = 1
        else:
            trace_binary = None
        if trace_binary is not None and trace_binary != real_label:
            stats["trace_label_mismatch"] += 1

        events = parse_features(features)
        if len(events) > window_size:
            stats["truncated_windows"] += 1
            kept = events[:window_size] if truncate_mode == "first" else events[-window_size:]
        elif len(events) < window_size:
            stats["padded_windows"] += 1
            kept = events
        else:
            kept = events

        row_index = len(block_ids)
        y[row_index] = real_label
        for column, event in enumerate(kept):
            token = token_map.get(event)
            if token is None:
                token = len(token_map) + 1
                token_map[event] = token  # tolerate events absent from templates
            if token > np.iinfo(np.int16).max:
                raise ValueError("Token id exceeds int16 range; reduce event vocabulary.")
            X[row_index, column] = token

        lowered = [templates.get(event, "").lower() for event in kept]
        if any(marker in text for text in lowered for marker in PROXY_MARKERS):
            y_proxy[row_index] = 1
        block_ids.append(block_id)

    used = len(block_ids)
    return (
        np.ascontiguousarray(X[:used]), y[:used], y_proxy[:used],
        np.asarray(block_ids, dtype=object), token_map, stats,
    )


def split_indices(
    n: int, y: np.ndarray, cfg: Config
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_normal, val_normal, test) indices.

    Train/validation contain ONLY real Normal blocks. The test set contains
    both classes: the unused Normal blocks plus every Anomaly block.
    """
    rng = np.random.default_rng(cfg.seed)
    indices = np.arange(n)
    normal = indices[y == 0].copy()
    anomaly = indices[y == 1].copy()
    if cfg.split_strategy == "random":
        rng.shuffle(normal)
        rng.shuffle(anomaly)

    train_size = int(len(normal) * cfg.train_frac)
    val_size = int(len(normal) * cfg.val_frac)
    train_normal = normal[:train_size]
    val_normal = normal[train_size:train_size + val_size]
    normal_test = normal[train_size + val_size:]
    test = np.concatenate([normal_test, anomaly])
    rng.shuffle(test)
    return train_normal, val_normal, test


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare(cfg: Config) -> DatasetBundle:
    """Build and persist the dataset artifacts. Stage: ``prepare``."""
    labels = load_labels(cfg.label_file)
    templates = load_templates(cfg.template_file)
    rows = load_traces(cfg.data_file)

    X, y, y_proxy, block_ids, token_map, stats = build_block_windows(
        rows, labels, templates, cfg.window_size, cfg.truncate_mode
    )
    if len(X) < 10:
        raise ValueError("Too few labelled blocks; check the input files.")

    train_normal, val_normal, test = split_indices(len(X), y, cfg)
    if cfg.max_train_windows is not None and len(train_normal) > cfg.max_train_windows:
        rng = np.random.default_rng(cfg.seed)
        train_normal = np.sort(
            rng.choice(train_normal, size=cfg.max_train_windows, replace=False)
        )
    if len(train_normal) == 0 or len(val_normal) == 0:
        raise ValueError("No normal blocks available for training/validation.")

    id_to_event = {token: event for event, token in token_map.items()}
    vocab_size = max(token_map.values()) + 1  # token 0 reserved for PAD

    label_counts = {
        "Normal": int((y == 0).sum()),
        "Anomaly": int((y == 1).sum()),
    }
    metadata: Dict[str, object] = {
        "data_file": str(cfg.data_file),
        "label_file": str(cfg.label_file),
        "template_file": str(cfg.template_file),
        "source_url": "https://github.com/logpai/loghub/tree/master/HDFS",
        "n_blocks": int(len(X)),
        "label_counts": label_counts,
        "real_anomaly_rate": round(float(y.mean()), 6),
        "label_semantics": (
            "REAL block-level labels from anomaly_label.csv (Normal=0, Anomaly=1). "
            "y_proxy is a secondary weak signal and is never used for training "
            "or threshold fitting."
        ),
        "event_vocabulary": len(token_map),
        "window_size": cfg.window_size,
        "truncate_mode": cfg.truncate_mode,
        "split_strategy": cfg.split_strategy,
        "seed": cfg.seed,
        "split_sizes": {
            "train_normal": int(len(train_normal)),
            "val_normal": int(len(val_normal)),
            "test_total": int(len(test)),
            "test_normal": int((y[test] == 0).sum()),
            "test_anomaly": int((y[test] == 1).sum()),
            "test_anomaly_rate": round(float(y[test].mean()), 6),
        },
        "quality": stats,
    }

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cfg.artifact("windows.npz"),
        X=X, y=y, y_proxy=y_proxy, block_ids=block_ids,
        train_normal_idx=train_normal, val_normal_idx=val_normal, test_idx=test,
    )
    _write_json(cfg.artifact("token_map.json"), token_map)
    _write_json(cfg.artifact("event_templates.json"), templates)
    _write_json(cfg.artifact("data_summary.json"), metadata)

    summary = [
        "# Résumé des données — HDFS_v1 (Loghub)",
        "",
        f"- Fichier de traces : `{cfg.data_file}`",
        f"- Étiquettes réelles : `{cfg.label_file}`",
        f"- Templates : `{cfg.template_file}`",
        f"- Blocs étiquetés : {len(X)}",
        f"- **Vraies étiquettes (block-level)** : {label_counts['Normal']} Normal / "
        f"{label_counts['Anomaly']} Anomaly ({float(y.mean()):.2%}).",
        f"- Vocabulaire d'événements : {len(token_map)} templates.",
        f"- Fenêtres : {cfg.window_size} événements par bloc (troncature : {cfg.truncate_mode}).",
        f"- Troncatures : {stats['truncated_windows']} ; paddings : {stats['padded_windows']}.",
        f"- Incohérences `Event_traces.Label` vs `anomaly_label.csv` : {stats['trace_label_mismatch']}.",
        f"- Entraînement : {len(train_normal)} blocs **normaux** uniquement.",
        f"- Validation (seuil) : {len(val_normal)} blocs **normaux** uniquement.",
        f"- Test : {len(test)} blocs ({(y[test] == 1).sum()} anomalies, "
        f"{(y[test] == 0).sum()} normales).",
        "",
        "## Fait observé",
        f"Le jeu contient {len(X):,} blocs dont {label_counts['Anomaly']:,} anomalies réelles "
        f"(~{float(y.mean()):.2%}). Le signal proxy (templates contenant « Exception » ou « WARN ») "
        f"marque {int(y_proxy.sum()):,} blocs : il ne doit jamais servir à l'entraînement.",
        "",
        "## Hypothèse",
        "Un autoencodeur entraîné sur des blocs normaux produit une erreur de reconstruction "
        "plus élevée sur les blocs anormaux ; le signal proxy peut corréler avec l'anomalie "
        "réelle mais reste une comparaison secondaire.",
        "",
        "## Limite",
        "Les étiquettes sont **block-level uniquement** : aucune attribution au niveau de "
        "l'événement n'est possible. La troncature peut masquer une défaillance survenant en fin "
        "de bloc, et la prévalence du test diffère de celle du jeu complet (toutes les anomalies "
        "sont placées dans le test).",
    ]
    (cfg.artifact("data_summary.md")).write_text("\n".join(summary) + "\n", encoding="utf-8")

    return DatasetBundle(
        X=X, y=y, y_proxy=y_proxy, block_ids=block_ids,
        train_normal_idx=train_normal, val_normal_idx=val_normal,
        test_idx=test, train_idx=train_normal,
        vocab_size=vocab_size, token_map=token_map, id_to_event=id_to_event,
        event_templates=templates, metadata=metadata,
    )


def load_bundle(cfg: Config) -> DatasetBundle:
    """Reload artifacts produced by :func:`prepare`."""
    # block_ids is a string/object array, hence allow_pickle=True is required.
    data = np.load(cfg.artifact("windows.npz"), allow_pickle=True)
    token_map = json.loads(cfg.artifact("token_map.json").read_text(encoding="utf-8"))
    templates = json.loads(cfg.artifact("event_templates.json").read_text(encoding="utf-8"))
    metadata = json.loads(cfg.artifact("data_summary.json").read_text(encoding="utf-8"))
    train_normal = data["train_normal_idx"]
    return DatasetBundle(
        X=data["X"], y=data["y"], y_proxy=data["y_proxy"],
        block_ids=data["block_ids"],
        train_normal_idx=train_normal, val_normal_idx=data["val_normal_idx"],
        test_idx=data["test_idx"], train_idx=train_normal,
        vocab_size=max(token_map.values()) + 1,
        token_map=token_map,
        id_to_event={token: event for event, token in token_map.items()},
        event_templates=templates, metadata=metadata,
    )
