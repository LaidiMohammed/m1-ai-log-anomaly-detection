# Comparaison des détecteurs — HDFS_v1 (étiquettes RÉELLES au niveau bloc)

- **Résultat principal** : calculé uniquement contre `y` issu de `anomaly_label.csv`.
- `proxy_eval` ci-dessous est une comparaison secondaire contre `y_proxy` (signal faible) et ne doit jamais être présenté comme le résultat principal.
- Seuil DL : 0.1199 (quantile 0.99 sur les blocs **normaux** de validation).
- Seuil Isolation Forest : 0.7113 (même quantile sur l'entraînement normal).
- Blocs de test : 128,484 dont 16,838 anomalies réelles.

| Modèle (étiquettes RÉELLES) | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|
| Autoencoder/LSTM | 0.920 | 0.764 | 0.835 | 0.972 | 0.904 | 12,867 | 1,117 | 3,971 | 110,529 |
| Isolation Forest | 0.725 | 0.085 | 0.152 | 0.795 | 0.362 | 1,430 | 543 | 15,408 | 111,103 |

## proxy_eval (comparaison secondaire — PAS le résultat principal)

- Precision : 0.359 | Recall : 0.160 | F1 : 0.222 | ROC-AUC : 0.836
- PR-AUC proxy : 0.470

## Fait observé
Les métriques principales sont mesurées sur les blocs de test étiquetés réellement.

## Hypothèse
Un modèle de reconstruction capte des motifs de séquence qu'un sac-de-mots Isolation Forest peut ignorer.

## Limite
Étiquettes block-level uniquement (pas d'attribution événement par événement) ; troncature des blocs longs ; prévalence du test différente du jeu complet.
