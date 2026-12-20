# Protocole V3 pré-enregistré — contacts de novo à grande échelle sur trRosetta et CASP16

Date de pré-enregistrement : 2026-12-20T01:55:00Z.

## Objectif et intégrité

Prédire des contacts résidu–résidu **Cα < 8 Å** depuis la seule séquence, sans MSA ni template. La métrique principale est le **top-L/5 long-range** (séparation de séquence ≥ 24) ; top-L long-range, ROC-AUC et average precision long-range sont secondaires.

- V1/V2 et leurs journaux restent gelés. V3 utilise un journal et des artefacts distincts.
- Le test trRosetta de 1 505 protéines et le holdout CASP16 de `data/casp16_holdout/` sont scellés avant les métriques de prédiction. Aucun ajustement de modèle, d’hyperparamètre ou de seuil après leur ouverture.
- Le holdout CASP contient 35 lignes, 22 séquences uniques et 16 cibles natives. Seules ces lignes ont une concordance indépendante avec les PDB expérimentaux ; les 16 autres lignes sont exclues des affirmations confirmatoires.
- L’agrégation CASP primaire est une moyenne macro sur les **16 cibles natives uniques** ; les 35 lignes sont un résultat secondaire pour ne pas surpondérer les séquences dupliquées.
- Les identités de séquence contre le corpus d’entraînement seront mesurées et publiées. Le résultat CASP complet est primaire ; un sous-groupe à identité globale < 0,30 est secondaire. On ne prétendra pas que toutes les cibles CASP sont sans homologue dans trRosetta.

## Données

- **Train : 12 041 protéines** et **validation : 1 505 protéines**, issues de `biomap-research/contact_prediction_binary`, source trRosetta/PDB, contacts < 8 Å, licence Apache-2.0. Les copies utilisées sont identiques ligne par ligne aux Parquet canoniques ; hashes consignés dans `data/casp16_holdout/manifest.json`.
- **Test trRosetta : 1 505 protéines**, scellé. Un sous-ensemble direct de 256 protéines est choisi déterministiquement par longueurs triées et indices `numpy.linspace`, uniquement pour comparer à coût égal les gros encodeurs.
- **CASP16 : 35 lignes vérifiées**, issues de `davidhd/contact_prediction_binary_casp16` et validées contre 24 PDB natifs officiels. Concordance moyenne des cartes de contacts : 0,989733. Les séquences, labels, cibles, PDB et hashes sont versionnés dans `data/casp16_holdout/`.
- La validation de 256 protéines utilise le même choix déterministe par longueurs triées et `numpy.linspace`. Elle sert à comparer les checkpoints et candidats. Les 1 505 validations ne sont résumées qu’après sélection, sans nouveau tuning.

## Modèles fixés avant les métriques CASP

1. **Baselines officielles zero-shot** : têtes de régression de contacts ESM publiées pour ESM-2 8M, 35M, 150M et 650M UR50D. Symétrisation, correction APC et régression sont appliquées couche par couche. L’équivalence streaming/full forward doit rester < 1e-5 en différence absolue maximale.
2. **Logistique supervisée 8M** : caractéristiques APC de toutes les têtes d’attention, entraînée sur les 12 041 protéines.
3. **Logistique supervisée 35M** : même méthode sur les 12 041 protéines.
4. **Logistique supervisée 150M** : même méthode sur les 4 096 premières protéines du train, limite de calcul documentée ; ce candidat ne sera pas présenté comme entraîné sur tout le corpus.
5. **Distillation 35M depuis 650M** : student 35M supervisé sur tout le corpus, avec en plus les probabilités du professeur officiel 650M sur les 1 024 premières protéines du train. Perte `0,5 × BCE dure + 0,5 × BCE douce` sur ce sous-ensemble, température 2,0 ; BCE dure ailleurs. Si l’extraction du professeur ne termine pas dans la limite de calcul, l’abandon sera documenté sans remplacement après ouverture du test.

Pour chaque protéine et chaque candidat supervisé : au plus 64 paires positives et 64 paires négatives long-range, tirage deterministic `seed = 42 + index`. Les caractéristiques sont les valeurs APC par tête aux paires échantillonnées. Standardisation calculée sur le train uniquement. Régression logistique binaire, AdamW lr 0,01, weight decay 1e-4, batch 1 024, 20 époques maximum, clip de gradient 5, seed 42. Checkpoints aux époques 5, 10 et 20 ; sélection sur les 256 validations par top-L/5 long-range puis ROC-AUC.

L’extraction des embeddings/attentions est un coût unique qui peut dépasser dix minutes. Chaque optimisation doit rester sous 20 minutes sur les 5 CPU et sous 5,9 Go RAM. Ces limites sont pré-enregistrées ; aucune réduction silencieuse du corpus n’est autorisée.

## Évaluation finale unique

Après sélection et commit du candidat :

- candidat sélectionné sur les **1 505 tests trRosetta** et les **35 lignes CASP** ;
- baselines officielles et candidat sur le sous-ensemble direct de **256 tests** et sur CASP pour la comparaison à périmètre identique ;
- benchmark CodeCarbon 12 protéines × 3 répétitions pour E_inf, séquentiel pour éviter la contention CPU ;
- aucune nouvelle itération sur ces tests, même en cas d’échec.

Succès principal : le candidat est à au plus **0,02** du 650M officiel en top-L/5 long-range sur le sous-ensemble direct et sur la macro CASP, avec E_inf inférieur. Succès étendu : il égalise ou bat le 650M sur au moins l’un de ces deux top-L/5. Tous les résultats négatifs et régressions seront publiés.

## Carbone et reproductibilité

- CodeCarbon France, CPU-load/TDP sans RAPL, pour acquisition, extraction, optimisation, évaluation et figures. Les échecs mesurés restent dans E_dev.
- Les recherches web initiales et les erreurs de harnais dont le tracker n’a pas été persisté sont déclarées **non quantifiées** ; E_dev V3 est donc une borne inférieure, sans estimation inventée.
- E_inf est normalisé depuis 12×3 inférences complètes. Le ROI utilise le 650M officiel comme référence et E_dev V3 séparément ; le cumul V1+V2+V3 peut être fourni en secondaire.
- Les Parquet bruts et caches de caractéristiques restent hors Git. Les scripts d’acquisition, hashes, petits poids de régression, holdout CASP, journaux, métriques et figures sont versionnés.
