# Green AI — distogrammes de protéines avec ESM-2 et PairCNN frugal

Benchmark réel et reproductible de prédiction structurale à partir de séquences protéiques. La V2 compare des encodeurs ESM-2 gelés et une tête à convolutions de paires sur des distogrammes Cα à 8 classes ; la V3 passe aux contacts binaires Cα < 8 Å sur trRosetta et CASP16. Chaque version mesure séparément le coût de R&D et le coût d’inférence avec CodeCarbon.

Ce projet ne réimplémente ni AlphaFold ni ESMFold : il isole le compromis précision/énergie de tâches structurales définies. V1/V2 utilisent de petites protéines X-ray ; V3 utilise les splits trRosetta à grande échelle et un holdout CASP16 validé contre des PDB natifs.

## Résultat V3 grande échelle — trRosetta et CASP16, décision REVERT

La V3 évalue de vrais contacts **Cα < 8 Å depuis la séquence seule**, sans MSA ni template, sur **12 041 protéines train**, **1 505 validation** et **1 505 test** trRosetta, puis sur **35 lignes CASP16 vérifiées / 16 cibles natives uniques**. Le candidat `supervised_150M` epoch 5 a été sélectionné sur 256 validations et commité dans `d49c46c` **avant** toute métrique test ou CASP16.

| Périmètre | Candidat 150M top-L/5 | 650M top-L/5 | Candidat ROC-AUC | 650M ROC-AUC |
|---|---:|---:|---:|---:|
| Test direct, 256 protéines | 0,6153 | **0,7606** | **0,8802** | 0,9166 |
| CASP16, macro 16 cibles | 0,4021 | **0,4700** | 0,8745 | **0,8762** |
| Test complet, 1 505 protéines | 0,6618 | non évalué sur ce périmètre | 0,8854 | non évalué sur ce périmètre |

- **Décision pré-enregistrée : REVERT.** Les écarts top-L/5 contre le 650M sont de **−0,1453** sur le test direct et **−0,0680** sur CASP16, au-delà de la tolérance de 0,02 ; le critère étendu échoue également. Le candidat n’est pas promu et aucune nouvelle itération n’a été lancée après l’ouverture des holdouts.
- Le compromis carbone est réel : E_inf **0,287461 contre 0,548679 gCO2eq/1 000 inférences** (**−47,61 %**), débit **1,90× supérieur**, et **147 729 202 contre 649 401 642 paramètres** (**−77,25 %**). Cela ne compense pas la perte de précision selon le protocole.
- Signaux secondaires honnêtes : sur CASP16, le ROC-AUC du candidat est proche du 650M ; dans le sous-groupe d’identité < 0,30 (**12 cibles**), il est de **0,87308 contre 0,87101**, tandis que le top-L/5 reste inférieur (**0,38775 contre 0,44565**). Ces résultats secondaires n’ont servi à aucun ajustement.
- Dernier journal carbone : E_dev V3 **1,731063 gCO2eq**, cumul V1+V2+V3 **2,193266 gCO2eq**, break-even V3 **6 627 inférences**, ROI à 1M **14 990,05 %**. Le ROI ne change pas la décision scientifique. Le journal fait autorité sur les snapshots des figures.

Livrables : [`README_V3.md`](README_V3.md), [`results/v3_dashboard.md`](results/v3_dashboard.md), [`results/v3_final_report.json`](results/v3_final_report.json), [`experiments_v3_log.json`](experiments_v3_log.json), [`results/v3_performance_carbon_roi.png`](results/v3_performance_carbon_roi.png), [`results/v3_validation_selection.png`](results/v3_validation_selection.png) et [`results/v3_audit.json`](results/v3_audit.json) (**364 contrôles réussis**). Les sections ci-dessous décrivent les expériences V1/V2 historiques, avec leurs propres datasets et protocoles gelés.

## Résultat confirmatoire V2 — nouveau holdout de 96 protéines

| Métrique | V1 650M | V1 8M distillé | **V2 150M PairCNN** |
|---|---:|---:|---:|
| Top-L/5 long-range | 0,3631 | 0,2404 | **0,3840** |
| Top-L long-range | 0,2244 | 0,1398 | **0,2306** |
| ROC-AUC long-range | 0,7877 | 0,7054 | **0,7928** |
| Average precision long-range | 0,2055 | 0,1216 | **0,2273** |
| Macro F1 | 0,2287 | 0,1885 | **0,2454** |
| Weighted F1 | 0,3710 | 0,3531 | **0,4122** |
| Accuracy | 0,3500 | 0,3942 | **0,4196** |
| E_inf / 1 000 protéines (gCO2eq) | 0,170182 | **0,003269** | 0,027423 |
| Débit (protéines/s) | 1,447 | **78,280** | 8,909 |

- Le PairCNN 150M **dépasse le 650M sur les sept métriques de précision de ce holdout**. Les critères principal et étendu pré-enregistrés dans [`PROTOCOL_V2.md`](PROTOCOL_V2.md) sont remplis : décision **KEEP**.
- **147 762 273 paramètres** contre 649 474 557 : **−77,249 %**. Par rapport au 650M re-mesuré, E_inf baisse de **83,886 %** et le débit est **6,16× supérieur**.
- `E_dev` cumulé V1+V2, échecs, acquisition, évaluations, exemple et figures inclus : **0,462203 gCO2eq**. Avec la référence V1 gelée, break-even : **3 777 inférences**, Carbon ROI à 1M : **26 377,60 %**. Avec le 650M re-mesuré sur le holdout V2 : **3 238 inférences** et **30 786,67 %**.
- Les modèles ont été figés et le nouveau holdout commité (`8c939f6`) **avant** les évaluations finales. Aucun tuning post-holdout n’a été effectué.

Livrables V2 : [`artifacts/best_model_v2.pt`](artifacts/best_model_v2.pt), [`experiments_v2_log.json`](experiments_v2_log.json), [`results/v2_dashboard.md`](results/v2_dashboard.md), [`results/v2_metrics.csv`](results/v2_metrics.csv), [`results/v2_protein_carbon_roi.png`](results/v2_protein_carbon_roi.png), [`results/v2_contact_map.png`](results/v2_contact_map.png) et leurs équivalents SVG. Le journal fait autorité pour le ROI final, qui inclut le coût de génération des figures postérieur à leur snapshot numérique.

## Intégrité expérimentale et données

- Développement V1 : **240 protéines X-ray**, 64–128 résidus, résolution ≤ 2,0 Å : 168 train, 24 validation et 48 `smoke` réservées aux tests de pipeline.
- Les **48 protéines de l’ancien holdout V1 sont reclassées validation V2** : elles ont servi à comparer les architectures et ne sont plus présentées comme un test indépendant.
- Nouveau holdout V2 : **96 protéines inédites**, 64–123 résidus. Les 288 protéines de développement/validation et les 96 protéines de test sont séparées par alignement global edlib avec identité strictement **< 0,30**. Maximum observé : **0,299065** contre les références et **0,292453** entre protéines du holdout.
- **384 protéines au total**, avec coordonnées Cα et provenance RCSB. Contacts : Cα–Cα < 8 Å ; paires medium ≥ 6 et long-range ≥ 24 en séparation de séquence.
- `eval.py` reste verrouillé par `eval.py.sha256`. `eval_v2.py`, `model_v2.py`, `train_v2.py` et leurs dépendances de métriques/dataset sont verrouillés par [`eval_v2.lock.json`](eval_v2.lock.json).
- Les datasets versionnés sont dans `data/` et `data/holdout_v2/`. Les PDB bruts, caches d’embeddings et résultats temporaires sont ignorés par Git.

## Architecture et boucle de R&D V2

`PairCNNHead` projette les résidus, construit des cartes de paires complètes produit/différence absolue avec séparations de séquence, applique des convolutions résiduelles **depthwise dilatées 1/2/4**, puis symétrise les logits. Les noyaux depthwise sont eux-mêmes symétrisés ; les tests vérifient symétrie, équivariance par renversement, backward et sérialisation.

Configuration fixe : rang 32, 32 canaux, dropout 0,1, 2 048 paires équilibrées par protéine, AdamW lr 5e-4, weight decay 1e-4, 30 époques maximum et 540 s. Augmentation par renversement de séquence et bruit gaussien léger. Le checkpoint est choisi sur les 24 protéines de validation V1 par top-L/5 long-range.

| Itération V2 | Top-L/5 long, validation V2 | ROC-AUC | E_inf / 1k (g) | Décision |
|---|---:|---:|---:|---|
| ESM-2 150M + PairCNN | **0,3508** | **0,7986** | 0,034868 | **WIN / sélection** |
| ESM-2 35M + PairCNN | 0,2176 | 0,7003 | 0,010526 | référence |
| ESM-2 8M + PairCNN | 0,1117 | 0,6333 | 0,004181 | référence |
| Distillation 150M → 35M | 0,1752 | 0,6741 | 0,008376 | **REVERT** |

La V1 et son meilleur modèle 8M distillé restent gelés dans [`experiments_log.json`](experiments_log.json) et [`results/dashboard.md`](results/dashboard.md). Sur son ancien holdout, ce modèle atteignait top-L/5 **0,2301** contre **0,2741** pour le 650M : la parité n’y était pas atteinte. Ces résultats ne sont pas mélangés avec le nouveau test V2.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Le requirements utilise l’index CPU officiel PyTorch en index supplémentaire. Les checkpoints ESM-2 sont téléchargés depuis Hugging Face au premier usage et mis en cache hors du repository.

## Reproduction

Préparation du nouveau holdout, après la préparation V1 décrite dans `PROTOCOL.md` :

```bash
.venv/bin/python -m data.acquire_page --start 600 --limit 600
.venv/bin/python -m data.prepare_holdout_v2 --target 96
```

Évaluations confirmatoires figées, benchmark 12 protéines × 3 répétitions :

```bash
.venv/bin/python eval.py --model-key esm2_650M --head artifacts/heavy_650M.pt \
  --data-dir data/holdout_v2 --split test --benchmark-proteins 12 --benchmark-repeats 3 \
  --output results/raw/v2_final_heavy_650M.json

.venv/bin/python eval.py --model-key esm2_8M --head artifacts/best_model.pt \
  --data-dir data/holdout_v2 --split test --benchmark-proteins 12 --benchmark-repeats 3 \
  --output results/raw/v2_final_best_8M.json

.venv/bin/python eval_v2.py --model-key esm2_150M --head artifacts/best_model_v2.pt \
  --data-dir data/holdout_v2 --split test --benchmark-proteins 12 --benchmark-repeats 3 \
  --output results/raw/v2_final_paircnn_150M.json
```

Génération de l’exemple et des livrables :

```bash
.venv/bin/python generate_example_v2.py
.venv/bin/python report_v2.py --figures-only
.venv/bin/python report_v2.py --tables-only
```

Toute nouvelle génération de figures ou d’exemple doit être ajoutée à `E_dev` avec son tracker CodeCarbon. Ne pas ouvrir le holdout pour ajuster les modèles : les architectures, hyperparamètres et critères sont fixés dans `PROTOCOL_V2.md`.

## Vérification

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile model.py model_v2.py esm_utils.py extract_embeddings.py \
  train.py train_v2.py eval.py eval_v2.py report.py report_v2.py audit_v2.py \
  generate_example.py generate_example_v2.py data/acquire_page.py data/prepare_holdout_v2.py
sha256sum -c eval.py.sha256
.venv/bin/python audit_v2.py
```

Les métriques incluent top-L/top-L/2/top-L/5 medium et long-range, ROC-AUC, average precision, accuracy, macro/weighted F1 et matrice de confusion 8×8. Les exports PNG/SVG V2 sont régénérés en double dans `report_v2.py` et comparés byte-for-byte.

## Comptabilité carbone

- `E_dev` inclut acquisition, préparation, faisabilité, smoke tests, extraction, entraînement, validation, évaluation, exemple et figures, y compris les échecs mesurés. Les compteurs V1 et V2 sont conservés séparément puis additionnés pour le ROI cumulé.
- `E_inf` est mesuré sur 12 protéines stratifiées × 3 répétitions du pipeline complet encodeur + tête, puis normalisé à 1 000 protéines.
- `ΔE_inf = E_inf_base − E_inf`, `Break-even = E_dev / ΔE_inf × 1000` et `Carbon ROI à 1M = ((1000 × ΔE_inf) − E_dev) / E_dev × 100 %`.
- Le ROI principal utilise le 650M V1 gelé (`0,149803 g/1k`) pour préserver la comparabilité ; le ROI secondaire utilise la nouvelle mesure (`0,170182 g/1k`).
- CodeCarbon fonctionne sans RAPL : puissances estimées par CPU-load/TDP avec intensité France. Ce ne sont pas des mesures au wattmètre.
- La première acquisition RCSB V1 interrompue n’a pas sauvegardé son tracker : le total mesuré est une borne inférieure. Les téléchargements réseau de checkpoints ne sont pas convertis en émissions inventées.

## Limites et orchestration

Un seul holdout de 96 petites protéines ne démontre pas une supériorité générale sur des protéines longues, d’autres familles ou AlphaFold/ESMFold. Les rôles Researcher, Engineer, Carbon_Auditor et Critic sont définis dans `agents/` et exécutés séquentiellement par l’orchestrateur, faute d’outil de sub-agents indépendants dans la session.
