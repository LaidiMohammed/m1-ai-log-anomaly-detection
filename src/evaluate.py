"""Evaluation stage against REAL block-level labels.

Primary results use ``y`` from anomaly_label.csv only. A clearly separated
``proxy_eval`` section repeats the same metrics against ``y_proxy`` for
comparison purposes only — it is never the primary result and never influences
training or threshold fitting.
"""

from __future__ import annotations

import csv
import json

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import Config
from .data_loader import load_bundle
from .model import build_model


def multi_hot(sequences: np.ndarray, vocab_size: int) -> np.ndarray:
    """Bag-of-events representation used by the Isolation Forest baseline."""
    features = np.zeros((len(sequences), vocab_size), dtype=np.float32)
    for row, sequence in enumerate(sequences):
        features[row, sequence] = 1.0
    return features


def _metrics(y_true: np.ndarray, scores: np.ndarray, predictions: np.ndarray) -> dict:
    """Compute a compact, well-defined metric dictionary."""
    result: dict = {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, scores)),
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, scores))
    else:
        result["roc_auc"] = float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    result.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return result


def _plot_comparison(
    cfg: Config,
    curves: list[tuple[str, np.ndarray, np.ndarray, float]],
) -> None:
    """Save a precision-recall comparison figure (best effort)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(7, 5))
        for label, precision, recall, ap in curves:
            plt.plot(recall, precision, label=f"{label} (AP={ap:.3f})")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall — REAL block-level labels (HDFS_v1)")
        plt.legend(loc="lower left")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(cfg.artifact("metrics_comparison.png"), dpi=120)
        plt.close()
    except Exception as exc:  # pragma: no cover - plotting is optional
        print(f"[warn] metrics figure skipped: {exc}")


def evaluate(cfg: Config) -> None:
    """Evaluate both detectors against REAL labels. Stage: ``evaluate``."""
    bundle = load_bundle(cfg)
    device = torch.device(
        cfg.device if cfg.device == "cuda" and torch.cuda.is_available() else "cpu"
    )

    model = build_model(cfg, bundle.vocab_size).to(device)
    model.load_state_dict(torch.load(cfg.model_path, map_location=device))
    threshold = float(
        json.loads(cfg.artifact("threshold.json").read_text(encoding="utf-8"))["value"]
    )

    test_positions = bundle.test_idx
    X_test = torch.as_tensor(bundle.X[test_positions], dtype=torch.long)
    y_test = bundle.y[test_positions]            # REAL labels — primary metric
    y_proxy_test = bundle.y_proxy[test_positions]  # secondary comparison only

    dl_errors = model.sequence_errors(X_test.to(device))
    dl_predictions = (dl_errors > threshold).astype(np.int64)

    # Baseline: Isolation Forest fitted on REAL Normal training blocks only.
    train_features = multi_hot(bundle.X[bundle.train_normal_idx], bundle.vocab_size)
    test_features = multi_hot(bundle.X[test_positions], bundle.vocab_size)
    iso = IsolationForest(
        n_estimators=200, contamination="auto", random_state=cfg.seed, n_jobs=-1
    )
    iso.fit(train_features)
    iso_train_scores = -iso.score_samples(train_features)
    iso_test_scores = -iso.score_samples(test_features)
    iso_threshold = float(np.quantile(iso_train_scores, cfg.threshold_quantile))
    iso_predictions = (iso_test_scores > iso_threshold).astype(np.int64)

    # PRIMARY: metrics against real block-level labels.
    dl_metrics = _metrics(y_test, dl_errors, dl_predictions)
    if_metrics = _metrics(y_test, iso_test_scores, iso_predictions)

    # SECONDARY: proxy comparison only, never a primary result.
    proxy_metrics = _metrics(y_proxy_test, dl_errors, dl_predictions)

    rows = []
    for name, metrics in [
        ("Autoencoder/LSTM (REAL y)", dl_metrics),
        ("Isolation Forest (REAL y)", if_metrics),
    ]:
        row = {"model": name}
        row.update(metrics)
        rows.append(row)
    with cfg.artifact("metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    comparison = [
        "# Comparaison des détecteurs — HDFS_v1 (étiquettes RÉELLES au niveau bloc)",
        "",
        "- **Résultat principal** : calculé uniquement contre `y` issu de `anomaly_label.csv`.",
        "- `proxy_eval` ci-dessous est une comparaison secondaire contre `y_proxy` "
        "(signal faible) et ne doit jamais être présenté comme le résultat principal.",
        f"- Seuil DL : {threshold:.4f} (quantile {cfg.threshold_quantile} sur les blocs "
        "**normaux** de validation).",
        f"- Seuil Isolation Forest : {iso_threshold:.4f} (même quantile sur "
        "l'entraînement normal).",
        f"- Blocs de test : {len(y_test):,} dont {int(y_test.sum()):,} anomalies réelles.",
        "",
        "| Modèle (étiquettes RÉELLES) | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, metrics in [
        ("Autoencoder/LSTM", dl_metrics),
        ("Isolation Forest", if_metrics),
    ]:
        comparison.append(
            f"| {name} | {metrics['precision']:.3f} | {metrics['recall']:.3f} "
            f"| {metrics['f1']:.3f} | {metrics['roc_auc']:.3f} "
            f"| {metrics['average_precision']:.3f} | {metrics['tp']:,} | {metrics['fp']:,} "
            f"| {metrics['fn']:,} | {metrics['tn']:,} |"
        )
    comparison += [
        "",
        "## proxy_eval (comparaison secondaire — PAS le résultat principal)",
        "",
        f"- Precision : {proxy_metrics['precision']:.3f} | Recall : {proxy_metrics['recall']:.3f} "
        f"| F1 : {proxy_metrics['f1']:.3f} | ROC-AUC : {proxy_metrics['roc_auc']:.3f}",
        f"- PR-AUC proxy : {proxy_metrics['average_precision']:.3f}",
        "",
        "## Fait observé",
        "Les métriques principales sont mesurées sur les blocs de test étiquetés réellement.",
        "",
        "## Hypothèse",
        "Un modèle de reconstruction capte des motifs de séquence qu'un sac-de-mots "
        "Isolation Forest peut ignorer.",
        "",
        "## Limite",
        "Étiquettes block-level uniquement (pas d'attribution événement par événement) ; "
        "troncature des blocs longs ; prévalence du test différente du jeu complet.",
    ]
    (cfg.artifact("comparison.md")).write_text("\n".join(comparison) + "\n", encoding="utf-8")

    # Predictions table for auditing and for the explanation stage.
    with cfg.artifact("predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["block_id", "y_true", "y_pred", "recon_error", "y_proxy"])
        for position, error, prediction, proxy in zip(
            range(len(test_positions)), dl_errors, dl_predictions, y_proxy_test
        ):
            writer.writerow([
                bundle.block_ids[test_positions[position]],
                int(y_test[position]), int(prediction), round(float(error), 6), int(proxy),
            ])

    # Precision-recall curves against the REAL labels.
    dl_precision, dl_recall, _ = precision_recall_curve(y_test, dl_errors)
    if_precision, if_recall, _ = precision_recall_curve(y_test, iso_test_scores)
    _plot_comparison(cfg, [
        ("Autoencoder/LSTM", dl_precision, dl_recall, dl_metrics["average_precision"]),
        ("Isolation Forest", if_precision, if_recall, if_metrics["average_precision"]),
    ])

    # Flagged blocks (y_pred == 1 and error > threshold) for Ollama explanations.
    order = np.argsort(-dl_errors)
    flagged = []
    for rank, position in enumerate(order[: max(10, cfg.max_explanations)], start=1):
        if dl_predictions[position] != 1 or dl_errors[position] <= threshold:
            continue
        block_index = test_positions[position]
        token_ids = [int(value) for value in bundle.X[block_index]]
        event_ids = [bundle.id_to_event.get(token, f"TOKEN_{token}") for token in token_ids]
        flagged.append({
            "rank": rank,
            "block_id": str(bundle.block_ids[block_index]),
            "reconstruction_error": round(float(dl_errors[position]), 6),
            "threshold": round(threshold, 6),
            "y_true": int(y_test[position]),
            "y_proxy": int(y_proxy_test[position]),
            "event_ids": event_ids,
            "templates": [bundle.event_templates.get(eid, "n/a") for eid in event_ids],
        })
    (cfg.artifact("flagged_sequences.json")).write_text(
        json.dumps(flagged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[evaluate] threshold={threshold:.6f} | test blocks={len(y_test):,} "
          f"| real anomalies={int(y_test.sum()):,}")
    for name, metrics in [("Autoencoder/LSTM", dl_metrics), ("Isolation Forest", if_metrics)]:
        print(f"[evaluate][REAL y] {name}: precision={metrics['precision']:.4f} "
              f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} "
              f"roc_auc={metrics['roc_auc']:.4f} pr_auc={metrics['average_precision']:.4f}")
        print(f"[evaluate][REAL y] {name} confusion: TN={metrics['tn']:,} FP={metrics['fp']:,} "
              f"FN={metrics['fn']:,} TP={metrics['tp']:,}")
    print(f"[evaluate][proxy_eval - SECONDARY ONLY] precision={proxy_metrics['precision']:.4f} "
          f"recall={proxy_metrics['recall']:.4f} f1={proxy_metrics['f1']:.4f} "
          f"roc_auc={proxy_metrics['roc_auc']:.4f} pr_auc={proxy_metrics['average_precision']:.4f}")
    print(f"[evaluate][proxy_eval - SECONDARY ONLY] confusion: TN={proxy_metrics['tn']:,} "
          f"FP={proxy_metrics['fp']:,} FN={proxy_metrics['fn']:,} TP={proxy_metrics['tp']:,}")
    print(f"[evaluate] {len(flagged)} flagged block(s) saved for explanation (NOT run).")
