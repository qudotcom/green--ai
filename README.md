# Green AI — distogrammes de protéines avec ESM-2 frugal

Projet de R&D à échelle réelle pour prédire des **distogrammes Cα à 8 classes** à partir de séquences protéiques. Des encodeurs ESM-2 gelés de **650M, 35M et 8M paramètres** sont comparés avec la même tête structurale entraînable. Le travail mesure à la fois la précision top-L et le coût carbone de la R&D et de l’inférence.

Ce projet ne prétend pas réimplémenter AlphaFold ou ESMFold : il isole le compromis entre la taille d’un encodeur de langage protéique et une tête de prédiction de distances.

## Résultat confirmatoire — holdout de 48 protéines

| Métrique | Baseline 650M | **8M distillé** |
|---|---:|---:|
| Top-L/5 long-range | 0,2741 | **0,2301** |
| Top-L long-range | 0,1870 | **0,1271** |
| ROC-AUC long-range | 0,7797 | **0,6907** |
| Average precision long-range | 0,1714 | **0,1230** |
| Macro F1 | 0,2148 | **0,1902** |
| Weighted F1 | 0,3603 | **0,3608** |
| Accuracy | 0,3376 | **0,4079** |
| E_inf / 1 000 protéines | 0,149803 gCO2eq | **0,002998 gCO2eq** |
| Débit | 1,644 protéines/s | **81,705 protéines/s** |

- **7 434 657 paramètres** contre 649 474 557 : **−98,855 %**.
- Le modèle frugal conserve **83,97 %** du top-L/5 long-range avec **2,00 %** de l’empreinte, soit **−97,999 % d’E_inf** et un débit **49,70× supérieur**. La parité n’est pas atteinte, notamment sur le top-L long-range, la ROC-AUC et le macro-F1.
- `E_dev` final, holdout et génération de la figure inclus : **0,137306 gCO2eq**. Break-even : **935 protéines**. Carbon ROI estimé à 1M : **+106 818 %**.
- Ce ROI repose sur une normalisation 12×3 et des estimations CodeCarbon sans RAPL ; il ne s’agit pas de 1 000 inférences 650M littéralement exécutées ni d’une mesure au wattmètre.

Livrables : [`artifacts/best_model.pt`](artifacts/best_model.pt), [`experiments_log.json`](experiments_log.json), [`results/dashboard.md`](results/dashboard.md), [`results/metrics.csv`](results/metrics.csv), [`results/protein_carbon_roi.png`](results/protein_carbon_roi.png) et [`results/contact_map_example.png`](results/contact_map_example.png). La carte utilise la protéine médiane supérieure des résultats figés ; sa génération est également comptée dans `E_dev`.

## Dataset réel et holdout indépendant

- **240 protéines de développement** X-ray, 64–128 résidus, résolution ≤ 2,0 Å : 168 train, 24 validation et 48 `smoke` réservées aux tests de pipeline.
- **48 protéines de holdout confirmatoire**, inédites pour le smoke test, l’entraînement et le choix des hyperparamètres.
- **288 protéines au total**, avec coordonnées Cα et provenance RCSB.
- Alignements globaux edlib : identité < **0,30** entre splits et entre le holdout et tout le développement.
- Contacts : Cα–Cα < 8 Å ; paires medium ≥ 6 et long-range ≥ 24 en séparation de séquence.

Les fichiers `data/proteins.npz`, `data/proteins.json`, `data/splits.json` et leur équivalent dans `data/holdout/` sont versionnés. Les PDB bruts et les embeddings volumineux sont reconstruits par les scripts et ignorés par Git.

## Modèle

L’encodeur ESM-2 est gelé. Une projection résiduelle apprentie produit des représentations de rang 48. Pour chaque paire de résidus, la tête combine produit, différence absolue et caractéristiques de séparation de séquence, puis prédit 8 classes de distance avec un MLP.

L’entraînement équilibre les classes de distance, utilise AdamW et sélectionne le checkpoint uniquement sur la validation par **top-L/5 long-range**. La distillation 35M → 8M est pré-enregistrée dans [`PROTOCOL.md`](PROTOCOL.md).

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Le requirements utilise l’index CPU officiel PyTorch en index supplémentaire. Les checkpoints ESM-2 sont téléchargés depuis Hugging Face au premier usage et mis en cache hors du repository.

## Reproduction

```bash
.venv/bin/python -m data.prepare_dataset --target 240 --candidate-limit 600
.venv/bin/python -m data.prepare_holdout --target 48

.venv/bin/python extract_embeddings.py --model-key esm2_650M --split development --batch-size 2 --start 0 --limit 96
.venv/bin/python extract_embeddings.py --model-key esm2_650M --split development --batch-size 2 --start 96 --limit 96

.venv/bin/python train.py --model-key esm2_650M \
  --output artifacts/heavy_650M.pt --metrics results/raw/heavy_train.json \
  --epochs 30 --rank 48 --hidden-dim 64 --max-pairs 1024 \
  --project-name heavy_650M

.venv/bin/python eval.py --model-key esm2_650M --head artifacts/heavy_650M.pt \
  --data-dir data --split validation --output results/raw/heavy_validation.json
```

L’évaluation confirmatoire utilise explicitement :

```bash
.venv/bin/python eval.py --model-key <MODELE> --head <HEAD> \
  --data-dir data/holdout --split test --output results/raw/final_eval.json \
  --example-output results/example_predictions.npz
```

Ne pas ouvrir le holdout pour ajuster les modèles. Le protocole fixe les modèles, les hyperparamètres et la règle Keep/Revert avant les expériences formelles.

## Vérification

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile model.py esm_utils.py extract_embeddings.py train.py eval.py report.py generate_example.py
sha256sum -c eval.py.sha256
.venv/bin/python report.py --log experiments_log.json --example results/example_predictions.npz --output-dir results
```

`eval.py` est verrouillé par `eval.py.sha256` et en lecture seule dans la session de mesure. Les métriques incluent top-L/top-L/2/top-L/5 medium et long-range, ROC-AUC, average precision, accuracy, macro/weighted F1 et la matrice de confusion 8×8.

## Comptabilité carbone

- `E_dev` inclut acquisition, préparation, faisabilité, smoke tests, extraction, entraînement et évaluation, y compris les échecs mesurés.
- `E_inf` est mesuré sur 12 protéines stratifiées × 3 répétitions du pipeline complet encodeur + tête, puis normalisé à 1 000 protéines.
- `ΔE_inf = E_inf_base − E_inf`, `Break-even = E_dev / ΔE_inf × 1000` et `Carbon ROI à 1M = ((1000 × ΔE_inf) − E_dev) / E_dev × 100 %`.
- CodeCarbon fonctionne sans RAPL : les puissances sont estimées par CPU-load/TDP avec intensité France. Ce ne sont pas des mesures au wattmètre.
- La première acquisition RCSB interrompue n’a pas sauvegardé son tracker : le total mesuré est une borne inférieure. Les téléchargements réseau de checkpoints ne sont pas convertis en émissions inventées.

## Orchestration

Les contrats dans `agents/` séparent Researcher, Engineer, Carbon_Auditor et Critic. Aucun outil de sub-agents indépendants n’est disponible dans la session : les rôles sont exécutés séquentiellement par l’orchestrateur et cette limite est consignée dans `experiments_log.json`.
