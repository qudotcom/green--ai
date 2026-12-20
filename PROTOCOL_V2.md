# Protocole V2 pré-enregistré — optimiser la précision structurale

Date de pré-enregistrement : 2026-12-20T00:52:59Z.

## Intégrité expérimentale

- Les résultats V1 et `experiments_log.json` restent gelés.
- Les 48 protéines de l’ancien holdout sont reclassées **validation V2** pour la recherche d’architecture. Elles ne seront plus présentées comme un test indépendant.
- Un **nouveau holdout V2 de 96 protéines** sera créé avant l’évaluation finale. Toute protéine devra avoir une identité edlib globale < 0,30 avec toutes les protéines utilisées pour l’entraînement et la validation V2, et avec les autres protéines du nouveau holdout.
- Seuls la référence V1 650M, la référence V1 8M distillée et le modèle V2 sélectionné seront évalués sur ce nouveau holdout. Aucun ajustement ne sera effectué après son ouverture.
- Les coûts V2 sont consignés dans `experiments_v2_log.json`, séparément du journal V1.

## Architecture candidate

`PairCNNHead` : projection des résidus, cartes de paires complètes produit/différence absolue, caractéristiques de séparation, convolutions résiduelles depthwise avec dilatations 1, 2 et 4, puis logits 8 classes symétrisés. La symétrie et l’équivariance par renversement de séquence sont testées unitairement.

Configuration initiale fixe : rang 32, 32 canaux, trois blocs résiduels, dropout 0,1, 2 048 paires équilibrées par protéine, AdamW lr 5e-4, weight decay 1e-4, 30 époques maximum et limite 540 s. Augmentation par renversement de séquence et léger bruit gaussien sur les embeddings.

## Itérations autorisées sur la validation V2

1. ESM-2 150M gelé + PairCNNHead.
2. ESM-2 35M gelé + PairCNNHead.
3. ESM-2 8M gelé + PairCNNHead.
4. Distillation du meilleur enseignant autorisé vers le meilleur étudiant 35M ou 8M, poids 0,5 et température 2,0.

Le checkpoint de chaque tête est choisi sur les 24 protéines de validation V1 par top-L/5 long-range. Les 48 protéines de validation V2 servent uniquement à comparer les architectures après entraînement.

Objectif de sélection : top-L/5 long-range ≥ 0,26, top-L long-range ≥ 0,17 et ROC-AUC long-range ≥ 0,75, avec E_inf ≤ 0,05 gCO2eq/1 000 protéines. À défaut, le meilleur compromis Pareto est retenu et l’échec de l’objectif est documenté. Les départages utilisent top-L long-range puis ROC-AUC.

## Critère du nouveau holdout

Succès principal si le candidat V2 :

- atteint un top-L/5 long-range à au plus 0,02 du 650M V1 ou mieux ;
- égale ou dépasse le top-L long-range et la ROC-AUC du meilleur modèle V1 8M.

Succès étendue : égaler ou dépasser le 650M V1 sur au moins top-L/5 ou ROC-AUC. Tous les résultats, y compris les échecs et les régressions, seront publiés.

## Carbone

Même méthode CodeCarbon France sans RAPL et normalisation 12×3 que V1. Le carbone reste une contrainte secondaire dans cette V2, sans masquer les mesures ni les échecs. Toute nouvelle acquisition, extraction, entraînement, validation et génération de figure est comptabilisée dans le journal V2.
