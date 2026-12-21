# Résumé des données — HDFS_v1 (Loghub)

- Fichier de traces : `C:\Users\pc\Documents\etude\m1\2P\m1-ai-log-anomaly-detection\data\preprocessed\Event_traces.csv`
- Étiquettes réelles : `C:\Users\pc\Documents\etude\m1\2P\m1-ai-log-anomaly-detection\data\preprocessed\anomaly_label.csv`
- Templates : `C:\Users\pc\Documents\etude\m1\2P\m1-ai-log-anomaly-detection\data\preprocessed\HDFS.log_templates.csv`
- Blocs étiquetés : 575061
- **Vraies étiquettes (block-level)** : 558223 Normal / 16838 Anomaly (2.93%).
- Vocabulaire d'événements : 29 templates.
- Fenêtres : 20 événements par bloc (troncature : first).
- Troncatures : 141170 ; paddings : 408820.
- Incohérences `Event_traces.Label` vs `anomaly_label.csv` : 0.
- Entraînement : 50000 blocs **normaux** uniquement.
- Validation (seuil) : 111644 blocs **normaux** uniquement.
- Test : 128484 blocs (16838 anomalies, 111646 normales).

## Fait observé
Le jeu contient 575,061 blocs dont 16,838 anomalies réelles (~2.93%). Le signal proxy (templates contenant « Exception » ou « WARN ») marque 132,100 blocs : il ne doit jamais servir à l'entraînement.

## Hypothèse
Un autoencodeur entraîné sur des blocs normaux produit une erreur de reconstruction plus élevée sur les blocs anormaux ; le signal proxy peut corréler avec l'anomalie réelle mais reste une comparaison secondaire.

## Limite
Les étiquettes sont **block-level uniquement** : aucune attribution au niveau de l'événement n'est possible. La troncature peut masquer une défaillance survenant en fin de bloc, et la prévalence du test diffère de celle du jeu complet (toutes les anomalies sont placées dans le test).
