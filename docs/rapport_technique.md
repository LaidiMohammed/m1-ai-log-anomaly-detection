# Rapport Technique — Projet 8
## Détection d'anomalies sur des séquences d'événements de journaux

**Équipe :** [à compléter] — **Encadrant :** [à compléter] — Date : 21/12/2026

---

### 1. Introduction et problématique

La détection d'anomalies dans les journaux système est un problème classique de cybersécurité : il s'agit d'identifier des comportements rares sans disposer d'étiquettes exhaustives au moment de l'entraînement. Nous formulons ici une détection **non supervisée** : un autoencodeur est entraîné à reconstruire des séquences d'événements, puis une séquence est déclarée anormale lorsque son erreur de reconstruction dépasse un seuil calibré sur des données normales.

La contrainte centrale est l'**absence de fuite de labels** : aucun bloc anomalie n'est utilisé pour l'entraînement, et le seuil est fixé uniquement sur un jeu de validation ne contenant que des blocs normaux. Les étiquettes réelles ne servent qu'à l'évaluation finale.

Le jeu **HDFS_v1** est retenu parce qu'il fournit des étiquettes **au niveau bloc** (Normal / Anomaly) et constitue un standard académique de la littérature (Loghub). Il permet une évaluation quantitative reproductible, contrairement à l'échantillon 2k qui ne contient ni `BlockId` ni étiquette officielle.

### 2. État de l'art ciblé (théorie)

**Autoencodeurs pour séquences.** DeepLog (Du et al., CCS 2017) modélise les journaux comme une séquence d'identifiants d'événements avec un LSTM et détecte les déviations par prédiction de l'événement suivant. LogAnomaly (Meng et al., ICDM 2019) enrichit cette approche par des représentations de templates et une détection sur vecteurs. Notre autoencodeur suit la même intuition — apprendre la distribution des séquences normales — mais reconstruit la séquence entière avec une perte d'entropie croisée masquée, l'erreur moyenne par séquence servant de score d'anomalie.

**Erreur de reconstruction et seuillage.** Le score est la perte de reconstruction moyenne sur les positions non-PAD. Le seuil est un quantile (0,99) de la distribution des scores sur un jeu de validation **normal uniquement** : cette calibration évite d'utiliser les étiquettes d'anomalie et limite le taux de faux positifs attendu.

**Isolation Forest comme baseline.** L'Isolation Forest (Liu et al., KDD 2008) isole les observations par partitions aléatoires. Nous l'appliquons à une représentation sac-de-mots (multi-hot) des événements du bloc, entraînée sur les mêmes blocs normaux. Elle sert de référence « classique » non séquentielle.

**Explication par LLM local.** Un LLM local (Ollama, `deepseek-r1:8b`) reçoit la séquence de templates d'un bloc signalé et renvoie un JSON strict décrivant la nature atypique, une cause probable et une gravité de 1 à 5. L'inférence reste sur la machine : aucun journal n'est transmis à un service tiers. Les causes produites sont des **hypothèses** et non des vérités établies.

### 3. Données et environnement

| Élément | Valeur mesurée |
|---|---|
| Jeu | HDFS_v1 (Loghub), https://github.com/logpai/loghub/tree/master/HDFS |
| Licence | Libre pour la recherche / usage académique ; citation obligatoire |
| Citation | J. Zhu, S. He, P. He, J. Liu, M. R. Lyu, *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023 ; complément Xu et al., SOSP 2009 |
| Date de consultation | 18/12/2026 |
| Blocs | **575 061** = 558 223 Normal (97,07 %) + 16 838 Anomaly (2,93 %) |
| Fichiers | `Event_traces.csv` (119,6 Mo), `anomaly_label.csv` (17,77 Mo), `HDFS.log_templates.csv` (1,6 Ko, 29 templates) |

**Stack logicielle (versions installées) :** Python 3.12.10, torch 2.16.0+cpu, torchvision 0.29.2+cpu, torchaudio 2.11.1+cpu, scikit-learn 1.10.0, matplotlib 3.11.2, numpy 2.5.5, pandas 3.1.2, requests 2.31.0. **Matériel :** HP EliteBook Ryzen 7 5850U, 16 Go RAM, **CPU uniquement**. **Ollama :** `deepseek-r1:8b` (5,2 Go) exécuté localement.

### 4. Méthodologie — 40 % théorie / 60 % pratique

Pipeline : `prepare → train → evaluate → explain` (`src/main.py`).

| Phase | Nature | Poids | Contenu |
|---|---|---:|---|
| État de l'art, formulation du problème, métriques | Théorie | 40 % | Autoencodeurs, seuillage, Isolation Forest, cadre d'explication, protocole d'évaluation |
| Préparation des données | Pratique | 15 % | Lecture de 575 061 blocs, tokenisation des 29 `EventId`, fenêtres de 20 événements, split |
| Entraînement | Pratique | 20 % | 50 000 blocs **normaux** (sur 334 933 disponibles), 10 époques, AdamW |
| Calibration du seuil | Pratique | 10 % | Quantile 0,99 sur 111 644 blocs normaux de validation → **0,119883** |
| Évaluation | Pratique | 10 % | Test de 128 484 blocs (16 838 anomalies réelles), métriques, baseline IF, proxy_eval |
| Explication locale | Pratique | 5 % | Ollama sur les blocs signalés, JSON strict |

**Garde-fou anti-fuite :** `train.py` n'accède qu'à `train_normal_idx` et `val_normal_idx` ; `bundle.y` et `bundle.y_proxy` ne sont jamais lus pendant l'entraînement ni la calibration. Le signal `y_proxy` (template contenant « Exception » ou « WARN ») est isolé dans une section secondaire.

Commandes exactes :

```bash
python src/main.py --stage prepare
python src/main.py --stage train --max-train-windows 50000 --epochs 10
python src/main.py --stage evaluate
python src/main.py --stage explain --max-explain 20
```

### 5. Résultats

**Tableau 1 — comparaison contre les étiquettes RÉELLES (blocs)**

| Modèle | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Autoencodeur (REAL y) | 0,9201 | 0,7642 | **0,8349** | **0,9719** | **0,9040** |
| Isolation Forest (REAL y) | 0,7248 | 0,0849 | 0,1520 | 0,7947 | 0,3620 |

**Tableau 2 — matrice de confusion de l'autoencodeur**

| | Prédit normal | Prédit anomalie |
|---|---:|---:|
| Réel normal | TN = 110 529 | FP = 1 117 |
| Réel anomalie | FN = 3 971 | TP = 12 867 |

**Tableau 3 — `proxy_eval` (signal secondaire, NON résultat principal)**

| Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---:|---:|---:|---:|---:|
| 0,359 | 0,160 | 0,2215 | 0,836 | 0,470 |

Matrice associée : TN = 88 159, FP = 8 961, FN = 26 341, TP = 5 023.

**Courbe d'apprentissage :** `train_loss` 0,334313 (époque 1) → 0,004440 (époque 10) ; `val_normal_error` 0,061920 → 0,006015. Aucun NaN ni Inf. Seuil final : 0,119883 (quantile 0,99 sur 111 644 blocs normaux). Seuil Isolation Forest : 0,7113.

**Extraits d'explications LLM** (identifiants anonymisés, tirés de `anomalies_with_ai_explanation.csv`) :

- `blk_***_A` (erreur 17,164, gravité 3) — « Erreur de reconstruction fréquente et terminations anormales des PacketResponder. » Cause proposée : « incohérences lors d'un rééquilibrage ou d'une réplication des blocs ».
- `blk_***_B` (erreur 15,773, gravité 5) — « erreur au-dessus du seuil, indiquant une corruption ou un problème de cohérence. » Cause proposée : « écriture sur un fichier corrompu ou problème de communication réseau ».
- `blk_***_C` (erreur 14,905, gravité 3) — « réception d'exceptions multiples lors du traitement du bloc. » Cause proposée : « injection de données corrompues ou manipulation du système de fichiers distribués ».

### 5bis. Analyse de séparation des classes (post-hoc, lecture seule)

Cette analyse est **read-only** : elle ne réentraîne pas le modèle et ne relance pas l'explication LLM. Elle est calculée à partir de `outputs/predictions.csv`, `outputs/windows.npz` et `outputs/threshold.json`.

**Tableau 4 — distribution de l'erreur de reconstruction par classe**

| Statistique | Normal (n = 111 646) | Anomalie (n = 16 838) |
|---|---:|---:|
| Moyenne | 0,005688 | 1,683672 |
| Médiane | 0,000012 | 1,447306 |
| p90 | 0,001427 | 3,755956 |
| p95 | 0,006697 | 3,957009 |
| p99 | 0,119974 | 6,347299 |
| Min / Max | 0,000001 / 4,640218 | 0,000012 / 17,163998 |
| Au-dessus du seuil (0,119883) | 1 117 (1,00 %) | 12 867 (76,42 %) |

Le p99 des blocs normaux (0,119974) est presque égal au seuil (0,119883) : cela est attendu puisque le seuil est précisément le quantile 0,99 de l'erreur sur la validation normale. Le taux de faux positifs est donc **fixé à environ 1 % des blocs normaux par construction**, et non émergent. Les faux négatifs ont une erreur quasi nulle (par exemple `blk_6251008381486964406`, erreur 0,000012), compatible avec une troncature aux 20 premiers événements qui écarte la défaillance survenue plus tard dans le bloc.

**Tableau 5 — signature événementielle (fréquence par bloc, normalisée par la taille de classe)**

| Event | Template | Normal | Anomalie | Delta |
|---|---|---:|---:|---:|
| E20 | Unexpected error trying to delete block | 0,000 | 0,205 | +0,205 |
| E7 | writeBlock received exception | 0,000 | 0,202 | +0,202 |
| E25 | ask to replicate | 0,003 | 0,207 | +0,204 |
| E18 | Starting thread to transfer block | 0,003 | 0,206 | +0,202 |
| E6 | Received block from source | 0,003 | 0,175 | +0,172 |
| E16 | Transmitted block | 0,003 | 0,174 | +0,171 |
| E13 | Receiving empty packet for block | 0,000 | 0,087 | +0,087 |
| E27 | Redundant addStoredBlock request | 0,000 | 0,057 | +0,057 |
| E9 | Received block of size | 3,000 | 1,888 | −1,112 |
| E11 | PacketResponder terminating | 3,000 | 1,898 | −1,102 |

Les blocs anormaux se caractérisent par la **présence** d'événements de défaillance ou de réplication (E20, E7, E13) absents des fenêtres normales de 20 événements, ainsi que par une redistribution des événements de routine — pas simplement par un plus grand nombre de lignes WARN. C'est cette structure séquentielle que l'autoencodeur exploite (F1 0,8349), là où Isolation Forest réduit le bloc à un sac-de-mots (F1 0,1520).

Le signal secondaire `y_proxy` marque 22,67 % des blocs normaux et 35,98 % des blocs anormaux : il est trop bruité pour servir à l'entraînement, ce qui justifie l'usage des étiquettes réelles au niveau bloc.

### 6. Discussion — Faits observés / Hypothèses / Limites

**FAITS OBSERVÉS.** 575 061 blocs, dont 16 838 anomalies réelles (2,93 %). Sur 128 484 blocs de test, l'autoencodeur obtient Precision 0,9201, Recall 0,7642, F1 0,8349, ROC-AUC 0,9719, PR-AUC 0,9040 ; confusion TN 110 529 / FP 1 117 / FN 3 971 / TP 12 867. Isolation Forest : F1 0,1520, ROC-AUC 0,7947. `proxy_eval` : F1 0,2215. Seuil 0,119883 calibré sur 111 644 blocs normaux. Loss 0,334313 → 0,004440 sans NaN. Explications : 8 blocs expliqués sur 10.

**HYPOTHÈSES.** L'autoencodeur exploitant la structure séquentielle des événements, il surpasse nettement Isolation Forest qui réduit le bloc à un sac-de-mots (F1 0,8349 contre 0,1520). Le proxy `Level == WARN` est trop bruité pour servir de vérité-terrain (F1 0,2215 contre 0,8349 avec les étiquettes réelles), ce qui justifie le passage au jeu HDFS_v1 complet plutôt qu'à l'échantillon 2k.

**LIMITES.** (i) Étiquettes **block-level uniquement** : aucune attribution de l'anomalie à un événement précis. (ii) Entraînement sur 50 000 blocs sur 334 933 disponibles (sous-échantillon imposé par le CPU). (iii) Explications LLM = hypothèses non vérifiées. (iv) Aucune généralisation inter-systèmes démontrée. (v) Seuil fixé à un seul percentile (0,99). (vi) Inférence CPU limitante : 8/10 explications obtenues, un bloc en erreur après timeout Ollama de 900 s et un bloc marqué `not_explained`.

Compléments de limites (analyse post-hoc) :
- Les 3 971 faux négatifs ont tous une erreur d'environ 0,000012 : la troncature aux 20 premiers événements est la cause probable (la défaillance survient plus tard dans le bloc).
- L'enrichissement en E20/E7 est **corrélationnel et non causal** : aucune attribution événement par événement n'est possible avec des étiquettes block-level.
- Le seuil est un seul percentile (0,99) : d'autres quantiles déplaceraient le compromis faux positifs / faux négatifs.

### 7. Reproductibilité

`seed=42`, `window_size=20` (troncature `first`), `max_train_windows=50 000`, `epochs=10`, `batch_size=64`, `lr=1e-3`, quantile 0,99. Versions épinglées dans `requirements.txt` ; graines et splits enregistrés dans `data_summary.json` et `windows.npz`. Jeu HDFS_v1 consulté le 18/12/2026 avec citation ci-dessus.

### 8. Conclusion et recommandations

L'autoencodeur est viable sur HDFS_v1 (F1 = 0,8349, ROC-AUC = 0,9719). Isolation Forest est insuffisant comme baseline séquentielle (F1 = 0,1520). Le LLM apporte une valeur qualitative, à traiter exclusivement comme hypothèse. Travaux futurs : attribution événement par événement, entraînement sur l'ensemble des 334 933 blocs normaux, variante LSTM, et réimplémentation Rust pour le débit.
