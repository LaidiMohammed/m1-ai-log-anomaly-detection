# AGENTS.md — m1-ai-log-anomaly-detection

## Project goal
Detect anomalies on sequences of log events ("Détection d'anomalies sur des
séquences d'événements de journaux") using the public HDFS Loghub dataset.
Train an unsupervised Deep Learning model (Autoencoder or LSTM) on NORMAL
sequences only, flag anomalies through a reconstruction-error threshold set on
a validation set, compare against an Isolation Forest baseline, and use a local
LLM (Ollama) to explain the atypical nature, probable cause and severity (1–5)
of flagged sequences. Respect the rubric: 40% theory / 60% practice, report
4–6 pages, distinguish observed facts / hypotheses / limits, and document every
choice, version and command in the README for reproducibility.

## Tech stack
- Python 3.10+, numpy, csv (stdlib)
- PyTorch (Autoencoder / LSTM), scikit-learn (Isolation Forest, metrics)
- FastAPI (explanation API), Next.js (dashboard)
- Ollama: deepseek-r1:8b (local explanation), qwen2.5-coder:7b (scripting)
- Jupyter notebooks, Git + Markdown

## Strict rules (NON-NEGOTIABLE)
- Autoencoder MUST be trained on normal sequences only (no label leakage).
- Threshold MUST be fitted on a validation set that contains only normal data;
  test labels are used for evaluation only.
- ONLY public datasets (HDFS Loghub). NEVER use real production logs or any
  private/confidential log data.
- The pipeline uses REAL block-level labels from `anomaly_label.csv`;
  `y_proxy` (weak Exception/WARN signal) must never be fed to the model at
  training or threshold time. Labels are block-level only — document this limit.
- Code comments in English, reports/docs in French.
- Every version, hyperparameter, split and command documented in README.md
  (fixed random seeds for reproducibility).
- LLM explanations must be treated as hypotheses, not proven root causes.

## Conventions
- Keep raw data immutable under data/; derived artifacts under outputs/.
- Log metrics in outputs/, never overwrite the raw dataset.
- Separate observed facts / hypotheses / limitations in every report section.
- Reports/docs in French; inline code comments in English.
