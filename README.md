# Green AI — débruitage audio frugal et Carbon ROI

Prototype de R&D sur CPU pour le débruitage de clips audio synthétiques. Une baseline spectrale profonde est comparée à des modèles à masque spectral de plus en plus frugaux. Le benchmark utilise 1 000 clips de test déterministes et rapporte le SNR de sortie ainsi que le gain par rapport au signal bruité.

## Installation

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Commandes

```bash
.venv/bin/python train.py --output artifacts/candidates/heavy.npz --metrics results/raw/heavy_train.json --hidden-layers 256,256,256 --epochs 25 --learning-rate 0.001 --project-name heavy_baseline
.venv/bin/python eval.py --model artifacts/candidates/heavy.npz --output results/raw/heavy_eval.json --repeats 10

.venv/bin/python train.py --output artifacts/candidates/iter0.npz --metrics results/raw/iter0_train.json --hidden-layers 24 --epochs 40 --learning-rate 0.003 --project-name iter0
.venv/bin/python eval.py --model artifacts/candidates/iter0.npz --output results/raw/iter0_eval.json --repeats 10

.venv/bin/python report.py --log experiments_log.json --output-dir results
```

## Intégrité scientifique

`eval.py` est verrouillé par `eval.py.sha256` et par des permissions en lecture seule. L’Engineer ne peut modifier que `model.py` et `train.py`. Les graines, les splits et la métrique sont fixes. Les résultats bruts sont dans `results/raw/`, le journal consolidé dans `experiments_log.json` et le graphique final dans `results/carbon_roi.png`.

## Comptabilité carbone

- `E_dev` cumule les émissions des entraînements et évaluations depuis l’itération 0, y compris les candidats revertés et les tentatives échouées lorsque leurs mesures sont disponibles.
- `E_inf` mesure uniquement le pipeline d’inférence, normalisé pour 1 000 clips ; la génération des données et le calcul des métriques sont comptés dans le coût d’évaluation de R&D, pas dans `E_inf`.
- `ΔE_inf = E_inf_base − E_inf`.
- `Break-even = E_dev / ΔE_inf × 1000` inférences.
- `Carbon ROI à 1M = ((1000 × ΔE_inf) − E_dev) / E_dev × 100 %`.

CodeCarbon fonctionne ici sans RAPL : la puissance CPU est estimée par son mode de charge CPU/TDP, avec une intensité hors ligne pour la France. Les valeurs ne constituent donc pas une mesure directe au wattmètre. Le coût des appels LLM et du raisonnement humain n’est pas mesuré.

## Orchestration

Les contrats `agents/researcher.md`, `engineer.md`, `carbon_auditor.md` et `critic.md` séparent les responsabilités. Dans cette session, aucun outil de création de sub-agents n’est disponible : les rôles sont exécutés séquentiellement par l’orchestrateur et cette limite est consignée dans le journal. Il ne s’agit pas de quatre processus d’agents indépendants.
