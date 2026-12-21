# Provenance des données — HDFS_v1

## Origine
- **Jeu :** HDFS_v1 (version prétraitée), Loghub — https://github.com/logpai/loghub/tree/master/HDFS
- **Licence :** libre pour la recherche et l'usage académique ; citation obligatoire.
- **Citation :** J. Zhu, S. He, P. He, J. Liu, M. R. Lyu, *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023. Complément : W. Xu et al., *Detecting Large-Scale System Problems by Mining Console Logs*, SOSP 2009 (HDFS_v1).
- **Date de consultation :** 18/12/2026.

## Fichiers utilisés
| Fichier | Taille mesurée | Rôle |
|---|---:|---|
| `preprocessed/Event_traces.csv` | 119,6 Mo (125 412 805 octets) | séquences d'événements par bloc (`Features`) |
| `preprocessed/anomaly_label.csv` | 17,77 Mo (18 637 554 octets) | étiquettes réelles `BlockId,Label` |
| `preprocessed/HDFS.log_templates.csv` | 1,6 Ko (1 607 octets) | vocabulaire `EventId,EventTemplate` (29 événements) |

Fichiers présents mais **non utilisés** par le pipeline : `preprocessed/HDFS.npz`, `preprocessed/Event_occurrence_matrix.csv`, `HDFS.log`.

## Effectifs mesurés
- **575 061 blocs** au total.
- **558 223 Normal** (97,07 %).
- **16 838 Anomaly** (2,93 %).

## Limites connues
- Étiquettes **au niveau bloc uniquement** : aucune attribution événement par événement.
- Journaux synthétiques issus d'un cluster de banc d'essai (pas de production réelle).
- Le champ `Features` est tronqué/paddé à `window_size=20` ; une défaillance en fin de bloc peut être masquée.
