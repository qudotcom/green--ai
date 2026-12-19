# Green AI — débruitage audio frugal et Carbon ROI

Prototype de R&D sur CPU pour le débruitage de clips audio synthétiques. Une baseline spectrale profonde est comparée à des modèles à masque spectral frugaux. Le benchmark verrouillé utilise 1 000 clips de test déterministes et rapporte le SNR de sortie ainsi que le gain par rapport au signal bruité.

## Résultat final

| Modèle | Paramètres | SNR | Gain SNR | E_inf / 1 000 inférences |
|---|---:|---:|---:|---:|
| Baseline lourde float64 | 198 017 | 5,511 dB | 4,364 dB | 1,584935e-06 gCO2eq |
| **Meilleur modèle frugal, iter 2 float32** | **6 345** | **3,602 dB** | **2,455 dB** | **3,063537e-07 ± 2,747174e-09 gCO2eq** |

- Réduction des émissions unitaires : **80,67 %** par rapport à la baseline lourde et **34,91 %** par rapport à l’itération 0 float64.
- Limite de précision : le SNR reste **1,909 dB** sous la baseline lourde ; l’objectif de parité n’est pas atteint.
- `E_dev` final, essais ratés et mesures de confirmation inclus : **3,180749e-03 gCO2eq**.
- Break-even final en imputant tout le coût R&D au meilleur modèle : **2 487 718 inférences**.
- Carbon ROI final à 1 million d’inférences : **−59,80 %**. Les économies opérationnelles à 1M, **0,001278581 gCO2eq**, ne remboursent pas encore les **0,003180749 gCO2eq** de R&D mesurée. Les ROI intermédiaires positifs ne doivent pas être présentés comme le bilan final.

## Décisions de la boucle

| Itération | Hypothèse | Décision | Enseignement |
|---:|---|---|---|
| 0 | Couche cachée de 24 unités, float64 | BASELINE | 6 345 paramètres, SNR 3,602 dB. |
| 1 | Goulot de 12 unités distillé, float64 | REVERT | SNR +0,137 dB, mais E_inf +4,74 % sur la mesure consolidée. |
| 2 | Inférence float32, poids et entraînement float64 | **WIN** | SNR inchangé et forte réduction du coût mesuré. |
| 3 | Goulot distillé de 12 unités + float32 | REVERT | Sur trois couples répliqués, SNR +0,137 dB mais E_inf moyen +2,96 % contre iter 2. |

## Livrables

- Modèle optimisé : [`artifacts/best_model.npz`](artifacts/best_model.npz).
- Artefacts versionnés : [`artifacts/iter0.npz`](artifacts/iter0.npz), [`artifacts/iter2.npz`](artifacts/iter2.npz) et [`artifacts/heavy_baseline.npz`](artifacts/heavy_baseline.npz).
- Historique complet, mesures brutes consolidées et décisions : [`experiments_log.json`](experiments_log.json).
- Tableau de bord : [`results/dashboard.md`](results/dashboard.md).
- Graphique PNG : [`results/carbon_roi.png`](results/carbon_roi.png).
- Graphique vectoriel : [`results/carbon_roi.svg`](results/carbon_roi.svg).
- Données du graphique : [`results/carbon_roi.csv`](results/carbon_roi.csv).

## Installation et vérification

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m py_compile model.py carbon_utils.py eval.py train.py report.py
sha256sum -c eval.py.sha256
.venv/bin/python report.py --log experiments_log.json --output-dir results
```

## Reproduire le modèle final

```bash
.venv/bin/python train.py \
  --output artifacts/best_model.npz \
  --metrics results/raw/final_train.json \
  --hidden-layers 24 \
  --epochs 40 \
  --learning-rate 0.003 \
  --project-name final_float32

.venv/bin/python eval.py \
  --model artifacts/best_model.npz \
  --output results/raw/final_eval.json \
  --repeats 1000
```

Les poids et les gradients restent en float64 ; seul le pipeline `predict_mask` utilise des poids et activations float32. La validation utilise le forward float64 courant afin de ne jamais sélectionner des poids sur la base d’un cache obsolète. Toute nouvelle exécution crée un nouveau coût R&D à ajouter au journal : les chiffres livrés correspondent uniquement aux mesures consignées dans `experiments_log.json`.

Pour rejouer les états historiques exacts, utiliser les tags `iter_0_BASELINE`, `iter_1_REVERT`, `iter_2_WIN` et `iter_3_REVERT`.

## Intégrité scientifique

`eval.py` est verrouillé par `eval.py.sha256` et par des permissions en lecture seule dans la session de mesure. L’Engineer ne peut modifier que `model.py` et `train.py`. Les graines, les splits, le prétraitement et la métrique sont fixes. Les émissions et résultats des tentatives invalides ou revertées sont conservés dans le journal.

## Comptabilité carbone

- `E_dev` cumule les entraînements, conversions et évaluations depuis l’initialisation, y compris les candidats revertés, la tentative défectueuse et les confirmations.
- `E_inf` mesure uniquement le pipeline d’inférence, normalisé pour 1 000 clips. La génération des données et le calcul des métriques sont comptés dans le coût d’évaluation de R&D, pas dans `E_inf`.
- `ΔE_inf = E_inf_base − E_inf`.
- `Break-even = E_dev / ΔE_inf × 1000` inférences.
- `Carbon ROI à 1M = ((1000 × ΔE_inf) − E_dev) / E_dev × 100 %`.

Les mesures préliminaires utilisent 10 répétitions, les mesures consolidées 200. La comparaison finale iter 2 / iter 3 utilise **trois évaluations indépendantes de 1 000 répétitions par modèle**, en alternant l’ordre. `E_inf` final est la moyenne de ces trois mesures et l’incertitude affichée est l’écart-type échantillon. Les confirmations tardives sont assignées à l’itération du modèle mesuré, sans double comptage dans le cumul final.

CodeCarbon fonctionne sans RAPL : la puissance CPU est estimée par son mode de charge CPU/TDP, avec une intensité hors ligne pour la France. Les valeurs ne constituent pas une mesure directe au wattmètre. Le coût des appels LLM et du raisonnement humain n’est pas mesuré.

## Orchestration et limites

Les contrats `agents/researcher.md`, `engineer.md`, `carbon_auditor.md` et `critic.md` séparent les responsabilités. Aucun outil de création de sub-agents n’était disponible : les rôles ont été exécutés séquentiellement par l’orchestrateur. Il ne s’agit pas de quatre processus d’agents indépendants.

Les résultats portent sur un jeu synthétique et un seul split de test. Ils démontrent la méthode de mesure et d’optimisation, pas une généralisation à des enregistrements réels ni une parité avec la baseline lourde.
