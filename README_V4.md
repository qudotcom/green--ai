# Green AI V4 — ESM-2 650M quantifié, précision préservée et carbone divisé par deux

## Verdict scientifique

**KEEP selon le critère principal pré-enregistré.** La quantification dynamique **INT8-ALL** du ESM-2 650M officiel conserve le top-L/5 à **0,003116** près sur un nouveau holdout RCSB de **256 protéines**, tout en réduisant E_inf de **53,99 %** et en augmentant le débit mesuré de **2,17×**. Le critère étendu consistant à égaler ou battre le top-L/5 du FP32 n’est pas atteint : il n’y a pas d’affirmation de précision supérieure sur cette métrique.

Tâche : prédire des contacts **Cα < 8 Å depuis la séquence seule**, sans MSA ni template. Métrique principale : top-L/5 avec séparation de séquence ≥ 24. Ce n’est **ni AlphaFold ni ESMFold complet**.

| Périmètre | Variant | Top-L/5 | Top-L | ROC-AUC | AP | E_inf gCO2eq/1k | Protéines/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation, 256 | FP32 | 0,789370 | 0,515266 | 0,913797 | 0,464416 | 0,704745 | 0,3359 |
| Validation, 256 | **INT8-ALL** | **0,789004** | 0,508577 | 0,911236 | 0,459461 | **0,476985** | **0,5099** |
| Validation, 256 | INT8-ALL-PC | 0,784753 | 0,509779 | 0,911116 | 0,460054 | **0,438738** | **0,5570** |
| Holdout RCSB, 256 | FP32 | **0,620341** | **0,395205** | 0,886855 | **0,369330** | 0,226931 | 1,0807 |
| Holdout RCSB, 256 | **INT8-ALL** | 0,617225 | 0,394943 | **0,887488** | 0,365677 | **0,104403** | **2,3499** |

Sur le holdout, la différence INT8-ALL − FP32 est de **−0,003116** pour le top-L/5, **−0,000262** pour le top-L, **+0,000633** pour le ROC-AUC et **−0,003653** pour l’AP. Le ROC-AUC légèrement supérieur ne change pas la métrique principale et ne suffit pas au critère étendu.

## Données et indépendance

- Développement : **12 041 train / 1 505 validation / 1 505 test** trRosetta, soit **15 051** séquences dans les références d’exclusion.
- Sélection V4 : uniquement les **256 validations** déterministes déjà définies en V3. Les tests V3 direct et CASP16 n’ont servi ni à sélectionner ni à confirmer V4.
- Nouveau test : **7 401 candidates RCSB** auditées sur les pages 1200 à 8400, dont **256 protéines X-ray ≤ 2,0 Å** retenues, longueurs **64–499** résidus, moyenne **190,41**.
- Sources retenues : **239 PDB + 17 mmCIF officiels**, lus directement avec Biopython. Le format, l’URL et le SHA-256 de chaque source sont dans `data/holdout_v4/proteins.json`.
- Exclusion par alignement global edlib Needleman–Wunsch contre les **15 051** séquences trRosetta, **384** protéines RCSB V1/V2 et **35** lignes CASP16 V3 : **15 470 références** au total.
- Identité maximale contre les références : **0,299611** ; identité interne maximale : **0,285714**, toutes deux strictement sous le seuil pré-enregistré de 0,30. Cela ne prouve pas une indépendance structurale ou évolutive.
- Les quatre pages initiales ayant donné seulement **85/2308**, l’extension a été pré-enregistrée dans `PROTOCOL_V4_ADDENDUM_HOLDOUT.md` et commitée dans `68e2ed2` avant les pages supplémentaires. La cible et le seuil n’ont pas changé.

Chaîne de conservation : sélection commitée dans **`6abdd54`**, addendum dans **`68e2ed2`**, holdout scellé dans **`ae8eeb2`**, tous avant les prédictions finales. `eval_holdout_v4.py` refuse de calculer les métriques finales si les commits de sélection et de gel sont absents ou si les hashes du holdout changent.

## Modèle et artefact

- Encodeur public : `facebook/esm2_t33_650M_UR50D`, révision **`08e4846e537177426273712802403f7ba8261b6c`**, **649 400 981 paramètres** hors pooler.
- Tête de régression de contacts officielle maintenue en FP32 ; symétrisation `A + A^T`, APC et sigmoid inchangés.
- INT8-ALL : quantification dynamique des poids de tous les `torch.nn.Linear` ciblés, activations quantifiées dynamiquement ; aucun fine-tuning ni calibration sur les labels.
- Artefact local : **653 182 941 octets**, SHA-256 **`08354b2d4284978f11cce35726a6d1dcf37149ab96c0c2d4eac8adea495a27e6`** ; rechargement vérifié bit-identique pendant la préparation.
- L’artefact dépasse la limite GitHub de 100 Mo : il reste dans `data/raw/v4_quantized/`, **hors Git**. Le script `quantization_v4.py`, la révision publique et le hash permettent de le régénérer ; il n’est pas présenté comme un fichier livré dans le dépôt.

INT8-ALL-PC est éligible et moins coûteux en énergie sur la validation, mais INT8-ALL est sélectionné par la règle pré-enregistrée : meilleur top-L/5 d’abord, puis ROC-AUC, puis E_inf. INT8-FFN et FP16-WEIGHTS sont abandonnés après trois tentatives chacun ; leurs échecs et coûts non finalisés restent documentés.

## Carbone et ROI

Mesures CodeCarbon hors ligne, **France**, estimation CPU-load/TDP sans RAPL. E_inf est normalisé à partir de **12 protéines stratifiées × 3 répétitions = 36 inférences complètes**, pas de 1 000 inférences littérales. Les benchmarks FP32 et INT8-ALL finaux utilisent les mêmes protéines.

- Gain : **0,122528 gCO2eq par 1 000 inférences**.
- E_dev V4 final du journal, rapport et audit inclus : **1,392769 gCO2eq** ; cumul V1+V2+V3+V4 : **3,586035 gCO2eq**.
- Break-even V4 recalculé au journal final : **11 367 inférences**.
- Carbon ROI V4 à 1M : **8 697,44 %**.
- ROI cumulé secondaire : break-even **29 267 inférences**, Carbon ROI **3 316,81 %**.

Le rapport JSON contient un snapshot antérieur à sa propre génération : E_dev **1,392214 g**, break-even **11 362**, ROI **8 700,95 %**. `experiments_v4_log.json` fait autorité et contient `current_carbon_roi` avec les coûts finaux. Les benchmarks sont inclus dans E_dev selon la convention conservative du dépôt et normalisés séparément comme E_inf ; ce ne sont pas deux totaux physiques indépendants à additionner.

Huit mesures interrompues ou non finalisées sont listées dans `unquantified_measurements` ; les téléchargements réseau et certaines opérations administratives ne sont pas inventés. E_dev est donc une **borne inférieure**.

## Livrables

- `results/v4_dashboard.md` : tableau de bord lisible.
- `results/v4_final_report.json` : sélection, métriques finales, critère, ROI, provenance et hashes.
- `results/v4_metrics.csv` et `results/v4_per_protein_metrics.csv` : exports tabulaires.
- `results/v4_performance_carbon_roi.{png,svg}` : holdout, précision, E_inf et ROI, axes top-L/5 à base zéro.
- `results/v4_validation_selection.{png,svg}` : sélection pré-holdout et réductions d’E_inf.
- `experiments_v4_log.json` : historique et comptabilité carbone faisant autorité.
- `results/v4_audit.json` : **530 contrôles, 0 échec**.
- `agents/v4_orchestration.md` : rôles Researcher, Engineer, Carbon_Auditor et Critic.

## Reproduction

Installer les dépendances et prépositionner les Parquet canoniques ainsi que le checkpoint PyTorch ESM-2 650M à la révision ci-dessus dans le cache Hugging Face. Les scripts utilisent `local_files_only=True` pour le modèle. La petite tête officielle `artifacts/contact_regression/esm2_650M.pt` est trackée.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
export HF_HOME=/tmp/greenai-hf
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=5
export PYTHONPATH=.
```

Préparer et évaluer les variants valides sur la validation :

```bash
for V in FP32 INT8-ALL INT8-ALL-PC; do
  .venv/bin/python prepare_quantization_v4.py --variant "$V" \
    --output "results/raw/v4_prepare_${V}.json"
  .venv/bin/python eval_quantization_v4.py --variant "$V" \
    --output "results/raw/v4_selection_${V}.json"
done
.venv/bin/python select_quantization_v4.py --output results/v4_selection.json
```

**Commiter `results/v4_selection.json` avant toute acquisition finale ou métrique holdout.** Reproduire ensuite les pages et le gel (l’addendum est requis pour les pages au-delà de 3000) :

```bash
for START in 1200 1800 2400 3000 3600 4200 4800 5400 6000 6600 7200 7800 8400; do
  .venv/bin/python data/acquire_page_v4.py --data-dir data --results-dir results/raw \
    --start "$START" --limit 600 --resolution 2.0 --min-length 64 --max-length 512
done
.venv/bin/python data/prepare_holdout_v4.py --data-dir data \
  --output-dir data/holdout_v4 --results-dir results/raw \
  --pages 1200 1800 2400 3000 3600 4200 4800 5400 6000 6600 7200 7800 8400 \
  --target 256 --resolution 2.0 --min-length 64 --max-length 512 \
  --addenda PROTOCOL_V4_ADDENDUM_HOLDOUT.md
```

**Commiter `data/holdout_v4/` avant les prédictions.** Puis évaluer une seule fois les deux modèles, dans l’ordre et sans concurrence :

```bash
.venv/bin/python eval_holdout_v4.py --variant FP32 \
  --output results/raw/v4_final_FP32.json
.venv/bin/python eval_holdout_v4.py --variant INT8-ALL \
  --output results/raw/v4_final_INT8-ALL.json
.venv/bin/python update_log_v4.py
.venv/bin/python report_v4.py
.venv/bin/python update_log_v4.py
.venv/bin/python audit_v4.py
.venv/bin/python update_log_v4.py
```

Les Parquet bruts, PDB/mmCIF, caches, artefacts quantifiés et résultats bruts restent hors Git. Sur un clone neuf, les commandes ci-dessus les régénèrent avant l’audit des hashes bruts. Les rôles ont été exécutés séquentiellement par l’orchestrateur, faute d’outil de sub-agents indépendants.
