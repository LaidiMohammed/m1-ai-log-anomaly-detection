# m1-ai-log-anomaly-detection

Détection d'anomalies sur des séquences d'événements de journaux — **HDFS_v1** (M1 Cybersécurité, Projet 8).

> **Ethics first.** Uniquement le jeu public **HDFS Loghub**. Aucun log de production réel. Les explications LLM sont générées localement via Ollama et présentées comme des **hypothèses**.

## 1. Quick start

```bash
# 1. Dependencies
python -m venv .venv
source .venv/Scripts/activate          # Git Bash on Windows
pip install -r requirements.txt

# 2. Verify Ollama and the reasoning model
# If 'ollama' is not on PATH, use the full path below:
# C:\Users\pc\AppData\Local\Programs\Ollama\ollama.exe list
ollama list
ollama pull deepseek-r1:8b

# 3. Run the whole pipeline (prepare -> train -> evaluate -> explain)
python src/main.py --stage all

# CPU-friendly quick run (recommended on the EliteBook R7 5850U)
python src/main.py --stage all --max-train-windows 50000 --epochs 10
```

Individual stages:

```bash
python src/main.py --stage prepare
python src/main.py --stage train
python src/main.py --stage evaluate
python src/main.py --stage explain --max-explain 20   # cap LLM explanations
```

`--max-explanations` / `--max-explain N` limits how many flagged blocks are sent to the local LLM (default 3).

## 2. Data provenance

| Item | Value |
|---|---|
| Dataset | **HDFS_v1** (Loghub preprocessed), https://github.com/logpai/loghub/tree/master/HDFS |
| License | Free for research/academic use; cite the papers below |
| Citation | J. Zhu, S. He, P. He, J. Liu, M. R. Lyu, *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, **ISSRE 2023**. Also W. Xu et al., *Detecting Large-Scale System Problems by Mining Console Logs*, **SOSP 2009** (HDFS_v1). |
| Date consulted | 18/12/2026 |
| Blocks | **575,061** — **558,223 Normal / 16,838 Anomaly** (2.93 %) |
| Labels | REAL block-level labels from `anomaly_label.csv` (`Normal`/`Anomaly`) |

Files used from `data/preprocessed/`:

| File | Role | Size |
|---|---|---|
| `Event_traces.csv` | block sequences (`BlockId,Label,Type,Features,TimeInterval,Latency`) | ~119.6 MB |
| `anomaly_label.csv` | authoritative real labels `BlockId,Label` | ~17.8 MB |
| `HDFS.log_templates.csv` | `EventId,EventTemplate` vocabulary (29 events) | < 1 MB |
| `Event_occurrence_matrix.csv`, `HDFS.npz` | preprocessed artifacts — **not used by this pipeline** | ~50 MB each |

`Features` stores event sequences like `[E5,E22,E11,...]`; one padded/truncated window of `window_size` events is built per block. Token 0 = PAD, EventIds 1..29 from sorted templates.

## 3. Label semantics and leakage guard

- `y` = **REAL** block-level label from `anomaly_label.csv` (0 Normal, 1 Anomaly).
- `y_proxy` = secondary weak signal only (kept template contains `Exception` or `WARN`). It is **never** used for training or threshold fitting.
- `train_normal_idx` / `val_normal_idx` contain only real Normal blocks.
- `test_idx` contains both classes (all 16,838 anomalies + unused Normal blocks).
- `train.py` deliberately never reads `bundle.y` or `bundle.y_proxy`.
- Threshold = quantile of reconstruction errors on **Normal validation blocks only**.

> Limite : les étiquettes sont block-level uniquement (aucune attribution événement par événement). La troncature peut masquer une défaillance en fin de bloc ; la prévalence du test (13,1 %) diffère du jeu complet (2,93 %) car toutes les anomalies sont placées dans le test.

## 4. Reproducibility

| Setting | Default |
|---|---|
| Seed | `42` (numpy, torch, scikit-learn) |
| Window size | `20` (`--window-size`, truncate mode `first` or `last`) |
| Split | Normal: 60 % train / 20 % val / 20 % test; all Anomaly → test |
| Max train blocks | `None` (all 334,933); use `--max-train-windows 50000` for fast CPU runs |
| Model | Autoencoder (or `--model lstm`), `emb_dim=16`, `hidden_dim=64`, `latent_dim=16` |
| Epochs / batch / lr | 30 / 64 / 1e-3 |
| Threshold quantile | 0.99 on Normal validation errors |
| Dependencies | numpy >=1.24,<3 ; torch >=2.0 ; scikit-learn >=1.3,<2 ; matplotlib >=3.7,<4 ; requests >=2.31,<3 ; Python 3.12.10 |
| Ollama | `deepseek-r1:8b` (local only, 127.0.0.1:11434) |

Record exact versions with `pip freeze > outputs/pip_freeze.txt`.

## 5. Metrics

**All primary metrics are computed against the REAL block-level labels** (`y` from `anomaly_label.csv`): Precision, Recall, F1, ROC-AUC, PR-AUC and confusion matrix. Isolation Forest is evaluated against the same real labels.

- `outputs/metrics.csv` — primary comparison table (clearly labeled REAL y).
- `outputs/comparison.md` — primary results + a clearly separated `proxy_eval` section (secondary only).
- `outputs/metrics_comparison.png` — precision-recall curves against real labels.
- `outputs/predictions.csv` — `block_id, y_true, y_pred, recon_error, y_proxy` for every test block.
- `outputs/anomalies_with_ai_explanation.csv` — `block_id, recon_error, why_atypical, probable_cause, severity, ollama_status`. If Ollama is unreachable, this file is written with headers only and a clear message is printed.

## 6. Environment / storage

Storage audit performed **18/12/2026 (read-only)**: C: had **6.92 GB free** (187.76 GB used) — below the 30 GB warning threshold. Reclaimable candidates were identified (pip cache ~1,064 MB, temp ~429 MB, `HDFS_v1.zip` ~178 MB, recycle bin ~3.8 MB, `HDFS.npz`/`Event_occurrence_matrix.csv` ~50 MB each).

Cleanup was subsequently confirmed and executed (~1.78 GB freed). The pipeline uses only `Event_traces.csv`, `anomaly_label.csv` and `HDFS.log_templates.csv`; `HDFS.npz` and `Event_occurrence_matrix.csv` are not needed by the code.

## 7. Résultats mesurés (21/12/2026)

| Métrique (étiquettes RÉELLES au niveau bloc) | Autoencodeur | Isolation Forest |
|---|---:|---:|
| Precision | 0,9201 | 0,7248 |
| Recall | 0,7642 | 0,0849 |
| F1 | **0,8349** | 0,1520 |
| ROC-AUC | **0,9719** | 0,7947 |
| PR-AUC | **0,9040** | 0,3620 |

Confusion (AE) : TN 110 529 / FP 1 117 / FN 3 971 / TP 12 867. `proxy_eval` (secondaire) : F1 0,2215. Seuil 0,119883 sur 111 644 blocs normaux de validation. Loss 0,334313 → 0,004440 en 10 époques, sans NaN. Explications : 8/10 blocs expliqués (1 timeout Ollama à 900 s, 1 `not_explained`). Rapport : `docs/rapport_technique.md`. Données : `data/README.md`.
