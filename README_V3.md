# Green AI V3 — contacts de novo à grande échelle

## Verdict scientifique

**REVERT.** Le candidat `supervised_150M` epoch 5 réduit fortement le coût d’inférence, mais n’atteint pas la précision top-L/5 du ESM-2 650M officiel dans la tolérance pré-enregistrée. Aucun modèle n’est promu et aucune itération supplémentaire n’a été exécutée après l’ouverture des holdouts.

| Périmètre | Modèle | Top-L/5 long | Top-L long | ROC-AUC long | AP long |
|---|---|---:|---:|---:|---:|
| Test direct, 256 protéines | Candidat 150M epoch 5 | 0,615331 | 0,393892 | **0,880205** | 0,338813 |
| Test direct, 256 protéines | 150M officiel | 0,631532 | 0,394695 | 0,870205 | **0,344752** |
| Test direct, 256 protéines | 650M officiel | **0,760634** | **0,492784** | **0,916613** | **0,452649** |
| CASP16, macro 16 cibles | Candidat 150M epoch 5 | 0,402063 | 0,223190 | 0,874455 | 0,205631 |
| CASP16, macro 16 cibles | 150M officiel | 0,423113 | 0,219515 | 0,866607 | 0,211529 |
| CASP16, macro 16 cibles | 650M officiel | **0,470035** | **0,257997** | **0,876174** | **0,268546** |

Sur les **1 505 tests trRosetta complets**, le candidat obtient top-L/5 **0,661774**, top-L **0,419412**, ROC-AUC **0,885444** et AP **0,355724**. Sur les 1 505 validations complètes, lues après sélection sans nouveau tuning, il obtient **0,668106 / 0,427614 / 0,885791 / 0,357386** dans le même ordre. Le 650M n’a pas été évalué sur le périmètre complet de 1 505 protéines : le protocole le réserve à la comparaison directe de 256 protéines et à CASP16.

Critères recalculés par `audit_v3.py` :

- test direct : différence top-L/5 **−0,145303**, échec de la tolérance ≥ −0,02 ;
- CASP16 : différence **−0,067972**, échec de la même tolérance ;
- E_inf inférieur au 650M : succès ;
- critère principal : **échec** ; critère étendu : **échec** ; décision : **REVERT**.

## Apports secondaires, sans promotion

- Sur CASP16 complet, le ROC-AUC du candidat (**0,874455**) est proche du 650M (**0,876174**) et supérieur à sa propre tête 150M officielle (**0,866607**).
- Dans le sous-groupe secondaire d’identité globale < 0,30 contre le train, **12 cibles CASP16**, le candidat obtient ROC-AUC **0,873080** contre **0,871008** pour le 650M. Le top-L/5 reste toutefois inférieur : **0,387748** contre **0,445645**.
- Le candidat utilise **147 729 202 paramètres**, contre **649 401 642** pour le 650M avec sa tête, soit **−77,25 %**.

- E_inf est de **0,287461 gCO2eq/1 000 inférences**, contre **0,548679** pour le 650M : **−47,61 %**. Le débit mesuré est **0,8488 contre 0,4456 protéines/s**, soit **1,90×**.
- Dernière comptabilité du journal : E_dev V3 **1,731063 gCO2eq**, cumul V1+V2+V3 **2,193266 gCO2eq**, break-even V3 **6 627 inférences**, Carbon ROI à 1M **14 990,05 %**. Le ROI cumulé secondaire est de **11 810,01 %**, avec break-even **8 396 inférences**. Ces valeurs ne modifient pas la décision REVERT.

## Données et intégrité

- Corpus principal : `biomap-research/contact_prediction_binary`, source trRosetta/PDB, contacts Cα < 8 Å, Apache-2.0. Train **12 041**, validation **1 505**, test **1 505**. Longueurs train : 40 à 2 082 résidus.
- Les copies de travail sont identiques ligne par ligne aux Parquet canoniques ; les hashes de lignes sont dans `data/casp16_holdout/manifest.json`.
- CASP16 : **35 lignes**, **22 séquences uniques**, **16 cibles natives uniques**. Concordance moyenne des labels avec les PDB natifs : **0,989733**. L’agrégation primaire est macro sur les 16 cibles ; les 35 lignes sont secondaires.
- Audit exhaustif edlib Needleman–Wunsch de chaque séquence CASP16 unique contre les **12 041** séquences train : **19/35 lignes** et **12/16 cibles** sous 0,30. Quatre cibles dépassent 0,30 ; maximum **0,325843**. Il n’est donc pas affirmé que tout CASP16 est sans homologue.
- Sélection sur 256 validations déterministes uniquement. Commit candidat `d49c46c`, chain-of-custody `06d00a5`, tag `v3_candidate_selected`, poussés avant les premières métriques test/CASP16. Le checkpoint retenu a SHA-256 `25e0245b1ad7c40bf47c5348137d14e6845ca4ea9497b5539d7946c3f6d352b4`.
- `eval.py` et les verrous V1/V2 sont inchangés. Les modifications post-holdout de `report_v3.py` concernent uniquement la lisibilité des figures ; les poids, hyperparamètres, seuils, prédictions et métriques n’ont pas changé.

## Modèles évalués

1. Têtes officielles zero-shot ESM de régression de contacts 8M, 35M, 150M et 650M UR50D, avec symétrisation, APC et régression officielle.
2. Régression logistique sur caractéristiques APC 8M et 35M, train complet de 12 041 protéines.
3. Régression logistique APC 150M sur les **4 096 premières** protéines, limite documentée et non présentée comme un train complet.
4. Distillation 35M depuis le 650M officiel sur les **1 024 premières** protéines, avec BCE dure sur tout le corpus. Elle n’améliore pas le top-L/5 validation par rapport au 35M supervisé.

Échantillonnage : au plus 64 positifs et 64 négatifs long-range par protéine, seed `42 + index`. Standardisation train uniquement, AdamW lr 0,01, weight decay 1e-4, batch 1 024, 20 époques, clip 5, seed 42. Checkpoints 5/10/20. Sélection par top-L/5 puis ROC-AUC sur 256 validations.

## Carbone

Benchmark séquentiel de **12 protéines stratifiées × 3 répétitions**, avec construction des paires, encodeur, APC et tête :

| Pipeline | E_inf gCO2eq/1 000 | Protéines/s |
|---|---:|---:|
| 8M officiel | 0,050075 | 4,8676 |
| 35M officiel | 0,106171 | 2,2892 |
| 150M officiel | 0,284182 | 0,8600 |
| Candidat 150M | 0,287461 | 0,8488 |
| 650M officiel | 0,548679 | 0,4456 |

CodeCarbon France, estimation CPU-load/TDP sans RAPL. E_inf est normalisé depuis 36 inférences, pas mesuré sur 1 000 inférences littérales. E_dev inclut les coûts persistés d’acquisition, extraction, optimisation, sélection, évaluation, benchmarks, audit et figures, y compris les échecs. Selon la convention conservative du dépôt, le benchmark est inclus dans E_dev et aussi normalisé comme E_inf : ce ne sont pas deux totaux physiques indépendants à additionner. Quelques courts contrôles et opérations administratives non trackés sont déclarés dans le journal ; E_dev est donc une borne inférieure.

## Reproduction

Installer les dépendances puis placer les Parquet aux chemins attendus par `extract_features_v3.py` :

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export HF_HOME=/tmp/greenai-hf
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=5
```

Chemins de données :

```text
data/raw/contact_prediction_binary_canonical/train-00000-of-00001.parquet
data/raw/contact_prediction_binary_canonical/valid-00000-of-00001.parquet
data/raw/contact_prediction_binary_canonical/test-00000-of-00001.parquet
```

Les révisions ESM, URLs des têtes officielles et hashes sont consignés dans `experiments_v3_log.json`. Les poids ESM doivent être présents dans le cache Hugging Face avant l’exécution, qui utilise `local_files_only=True`. Les Parquet bruts et caches de caractéristiques restent hors Git.

Tests et audit d’identité :

```bash
.venv/bin/python run_tests_v3.py
.venv/bin/python -m data.audit_casp16_identity
```

Extraction des caractéristiques, exemple 8M ; reproduire les trois autres configurations de `PROTOCOL_V3.md` :

```bash
.venv/bin/python extract_features_v3.py --model-key esm2_8M --split train --mode sample \
  --limit 12041 --result-path results/raw/v3_extract_sample_8M_train.json
.venv/bin/python extract_features_v3.py --model-key esm2_35M --split train --mode sample \
  --limit 12041 --result-path results/raw/v3_extract_sample_35M_train.json
.venv/bin/python extract_features_v3.py --model-key esm2_150M --split train --mode sample \
  --limit 4096 --result-path results/raw/v3_extract_sample_150M_train.json
.venv/bin/python extract_features_v3.py --model-key esm2_650M --split train --mode teacher \
  --limit 1024 --result-path results/raw/v3_extract_teacher_650M_train.json
```

Entraînement :

```bash
for EXP in supervised_8M supervised_35M supervised_150M distill_35M_from_650M; do
  .venv/bin/python train_v3.py --experiment "$EXP" \
    --result-path "results/raw/v3_train_${EXP}.json"
done
```

Pour chaque expérience, extraire les 256 validations avec `--mode predict --stage selection --benchmark-selection 256 --include-official --cache-tag selection_<EXP>` et les trois checkpoints, puis appeler `eval_v3.py summarize`. Ensuite :

```bash
.venv/bin/python eval_v3.py select \
  --inputs results/raw/v3_selection_metrics_supervised_8M.json \
    results/raw/v3_selection_metrics_supervised_35M.json \
    results/raw/v3_selection_metrics_supervised_150M.json \
    results/raw/v3_selection_metrics_distill_35M_from_650M.json \
  --output results/v3_selection.json
```

**Commiter et pousser le candidat avant toute commande `--stage final` sur `test` ou `casp16`.** Les évaluations finales utilisent `extract_features_v3.py` puis `eval_v3.py summarize` sur :

- candidat seul : validation et test complets, `--cache-tag candidate_full` ;
- quatre modèles : test `--benchmark-selection 256` et CASP16 complet, `--cache-tag direct --include-official`, avec le checkpoint candidat ajouté pour le 150M.

Benchmark et livrables :

```bash
.venv/bin/python benchmark_inference_v3.py --model-key esm2_8M \
  --output results/raw/v3_inference_esm2_8M_official.json
.venv/bin/python benchmark_inference_v3.py --model-key esm2_35M \
  --output results/raw/v3_inference_esm2_35M_official.json
.venv/bin/python benchmark_inference_v3.py --model-key esm2_150M \
  --output results/raw/v3_inference_esm2_150M_official.json
.venv/bin/python benchmark_inference_v3.py --model-key esm2_650M \
  --output results/raw/v3_inference_esm2_650M_official.json
.venv/bin/python benchmark_inference_v3.py --model-key esm2_150M \
  --candidate artifacts/v3_candidates/supervised_150M/epoch_5.pt \
  --output results/raw/v3_inference_esm2_150M_candidate.json

.venv/bin/python update_log_v3.py
.venv/bin/python report_v3.py
.venv/bin/python update_log_v3.py
.venv/bin/python audit_v3.py
```

## Livrables et vérification

- `results/v3_dashboard.md` : tableau de bord lisible.
- `results/v3_final_report.json` : métriques agrégées, sources, hashes, sous-groupes et décision.
- `results/v3_metrics.csv` et `results/v3_per_protein_metrics.csv` : exports tabulaires.
- `results/v3_performance_carbon_roi.{png,svg}` : précision, E_inf et ROI.
- `results/v3_validation_selection.{png,svg}` : sélection et zoom des deux candidats 35M.
- `experiments_v3_log.json` : historique et comptabilité carbone faisant autorité.
- `results/v3_audit.json` : **364 contrôles, 0 échec** ; suite unittest : **23 tests réussis**.

Les rôles Researcher, Engineer, Carbon_Auditor et Critic sont documentés dans `agents/v3_orchestration.md`. Ils ont été exécutés séquentiellement par l’orchestrateur, faute d’outil de sub-agents indépendants dans la session.
