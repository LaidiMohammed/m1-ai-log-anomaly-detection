# FICHE TECHNIQUE — Projet 8 : Détection d'anomalies sur des séquences d'événements de journaux

## 1. Titre et Équipe
**Titre :** Détection d'anomalies sur des séquences d'événements de journaux (HDFS)
**Matière :** M1 Cybersécurité — Projet 8 (IA & Cybersécurité)
**Équipe :** [Nom du binôme / groupe — à compléter]
**Encadrant :** [À compléter] — **Date :** 18/12/2026

## 2. Objectif
Conformément au sujet officiel, détecter des anomalies dans des séquences
d'événements de journaux publics HDFS :
- Entraîner un **modèle Deep Learning non supervisé** (Autoencodeur ou LSTM)
  **uniquement sur des séquences normales**.
- Détecter les anomalies via une **erreur de reconstruction** dont le seuil est
  fixé sur un **jeu de validation** (sans fuite de labels).
- Comparer avec une **baseline Isolation Forest** (scikit-learn).
- Utiliser un **LLM local via Ollama** pour expliquer la nature atypique, la
  cause probable et la **gravité (1–5)** des séquences signalées.
- Produire un rapport de **4 à 6 pages** distinguant faits observés, hypothèses
  et limites, avec un `README.md` reproductible (graines, versions, commandes).

## 3. Environnement et Ressources
| Ressource | Rôle | Version / Référence | Licence / Justification |
|---|---|---|---|
| HDFS_v1 Loghub (jeu complet prétraité) | Jeu de données public | `Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv`, https://github.com/logpai/loghub/tree/master/HDFS | Licence Loghub : **libre pour recherche/académique**, citation obligatoire : J. Zhu, S. He, P. He, J. Liu, M.R. Lyu, *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*, ISSRE 2023. Également Xu et al., SOSP 2009 (HDFS_v1). Données publiques uniquement. |
| PyTorch | Autoencodeur / LSTM | >=2.0 | Open source (BSD-3-Clause) ; entraînement local. |
| scikit-learn | Isolation Forest, métriques | >=1.3,<2 | Open source (BSD-3-Clause) ; baseline reproductible. |
| numpy / csv (stdlib) | Préprocessing des séquences | numpy >=1.24,<3 | Open source ; parsing du CSV structuré. |
| FastAPI / Next.js | API d'explication / tableau de bord | versions pinées | Open source ; affichage local des résultats. |
| Ollama (deepseek-r1:8b) | Explication locale des anomalies | modèle local | 100 % local, aucun log envoyé à un service externe. |

**Justification du choix de HDFS Loghub :** jeu de données public et utilisé
comme référence en recherche ; le jeu prétraité HDFS_v1 fournit des étiquettes
réelles au niveau bloc (575 061 blocs), ce qui permet une évaluation rigoureuse.
Aucun log de production réel n'est utilisé, conformément à la contrainte éthique.

**Fait observé (jeu complet HDFS_v1) :** `Event_traces.csv` contient 575 061
blocs ; `anomaly_label.csv` fournit de **vraies étiquettes au niveau bloc** :
558 223 Normal / 16 838 Anomaly (2,93 %). Le champ `Features` encode la
séquence d'événements du bloc (`[E5,E22,...]`). Nous construisons une fenêtre
de 20 événements par bloc (tronquée ou paddée, PAD=0). Les 29 templates
`EventId` servent de vocabulaire. Un signal secondaire `y_proxy` (template
contenant « Exception » ou « WARN ») est conservé pour comparaison uniquement.

## 4. Méthodologie (40 % théorie / 60 % pratique)
| Phase | Nature | Poids | Activités | Livrable intermédiaire |
|---|---|---|---|---|
| État de l'art (autoencodeurs, LSTM, IF) | Théorie | 15 % | Revue bibliographique, choix du modèle | Synthèse théorique |
| Formulation du problème & métriques | Théorie | 15 % | Erreur de reconstruction, seuil, métriques (precision/recall/F1, ROC-AUC, PR-AUC) | Protocole d'évaluation |
| Éthique & reproductibilité | Théorie | 10 % | Données publiques, pas de fuite de labels, README, graines | Charte reproductibilité |
| Acquisition & preprocessing HDFS | Pratique | 15 % | Lecture des 575 061 blocs, tokenisation `EventId`, fenêtrage, split | Jeux `data/` + `outputs/` |
| Entraînement (normal uniquement) | Pratique | 20 % | Autoencodeur/LSTM sur 334 933 blocs **réellement normaux**, courbes de loss | Modèle + courbes `outputs/` |
| Seuil & baseline Isolation Forest | Pratique | 15 % | Seuil sur 111 644 blocs normaux de validation, comparaison IF | Tableau comparatif |
| Explication LLM & dashboard | Pratique | 10 % | Ollama : nature, cause probable, gravité 1–5 ; API + UI | Sorties `outputs/` + dashboard |
| **Total** | | **100 %** | **40 % théorie / 60 % pratique** | |

**Rigueur scientifique :** chaque résultat est classé en
- **Fait observé** : métrique mesurée, distribution de l'erreur de reconstruction,
  exemple de séquence signalée (LineId, tokens, score) ;
- **Hypothèse** : cause probable avancée par le LLM ou l'analyse (à valider) ;
- **Limite** : étiquettes block-level uniquement (pas d'attribution événement par
  événement), troncature des blocs longs, prévalence du test (13,1 %) différente
  du jeu complet, explications LLM non vérifiées.

**Contrainte absolue vérifiée dans le code :** `train.py` n'utilise que
`train_normal_idx` ; `threshold.json` est calibré uniquement sur
`val_normal_idx` ; les étiquettes de test ne sont consommées que par
`evaluate.py`. Aucune fuite de labels.

## 5. Livrables Attendus (checklist conforme au PDF)
- [x] Jeu HDFS_v1 (575 061 blocs, vraies étiquettes) documenté (URL + licence + citation).
- [x] Pipeline de preprocessing reproductible (tokenisation, fenêtrage).
- [x] Autoencodeur/LSTM entraîné **sur normal uniquement** (code + courbes).
- [x] Seuil d'erreur de reconstruction calibré sur validation (documenté).
- [x] Comparaison quantitative avec Isolation Forest (tableau de métriques).
- [x] Explications locales Ollama : nature atypique, cause probable, gravité 1–5.
- [ ] Tableau de bord FastAPI + Next.js (optionnel selon rubrique pratique).
- [ ] Rapport de **4 à 6 pages** (faits / hypothèses / limites).
- [x] `README.md` reproductible (versions, graines, commandes, split).
- [x] `AGENTS.md` et `fiche_technique.md` présents dans le dépôt.

## 6. Consignes Éthiques Impératives
- **Données publiques uniquement :** utiliser exclusivement le jeu HDFS Loghub ;
  **aucun log de production réel**, aucun journal d'entreprise ou donnée privée.
- **Pas de fuite de labels :** aucune étiquette (même proxy) utilisée à
  l'entraînement ni au réglage du seuil ; les labels servent uniquement à
  l'évaluation finale.
- **Aucun scan réseau :** ce projet est purement analytique ; aucune cible externe.
- **LLM local :** toutes les explications sont générées localement via Ollama,
  sans transmission de données à un service tiers.
- **Interprétation prudente :** les causes proposées par le LLM sont des
  **hypothèses** et non des vérités établies ; elles sont clairement étiquetées.
- **Traçabilité :** versions, hyperparamètres, graines et commandes documentés
  dans le README pour une reproductibilité intégrale.

## 7. Résultats mesurés (21/12/2026)
- Jeu : 575 061 blocs (558 223 Normal / 16 838 Anomaly, 2,93 %).
- Entraînement : 50 000 blocs normaux, 10 époques, loss 0,334313 → 0,004440, aucun NaN.
- Seuil : 0,119883 (quantile 0,99 sur 111 644 blocs normaux de validation).
- Test : 128 484 blocs dont 16 838 anomalies réelles.
- Autoencodeur (étiquettes RÉELLES) : Precision 0,9201 ; Recall 0,7642 ; F1 0,8349 ; ROC-AUC 0,9719 ; PR-AUC 0,9040 ; TN 110 529 / FP 1 117 / FN 3 971 / TP 12 867.
- Isolation Forest (étiquettes RÉELLES) : F1 0,1520 ; ROC-AUC 0,7947.
- `proxy_eval` (secondaire) : F1 0,2215.
- Explications : 8/10 blocs expliqués, 1 timeout Ollama 900 s, 1 `not_explained`.
- Rapport détaillé : `docs/rapport_technique.md`.
