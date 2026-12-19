# ESM-2 / distogrammes PDB — tableau de bord

Dataset : **288 protéines réelles** (240 développement + 48 holdout). Identité maximale développement inter-splits : **0.298969** ; holdout contre développement : **0.292035**.

## Validation — sélection des modèles

| Modèle | Paramètres encodeur + tête | Top-L/5 long | Top-L long | ROC-AUC long | AP long | Macro F1 | E_inf / 1k (gCO2eq) | E_dev cumulé (g) | Break-even | ROI 1M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 650M | 649474557 | 0.3811 | 0.1790 | 0.7299 | 0.1554 | 0.1961 | 1.523470e-01 | 9.479964e-02 | n/a | n/a |
| 35M | 33303097 | 0.1306 | 0.0642 | 0.6916 | 0.0651 | 0.1636 | 6.951170e-03 | 1.053517e-01 | 725 | 137910.00 % |
| 8M | 7434657 | 0.1321 | 0.0975 | 0.6501 | 0.0667 | 0.1748 | 3.112913e-03 | 1.131925e-01 | 758 | 131740.95 % |
| 8M distillé | 7434657 | 0.1609 | 0.1034 | 0.6326 | 0.0720 | 0.1684 | 2.963859e-03 | 1.220164e-01 | 817 | 122328.78 % |

## Holdout confirmatoire — modèles figés

| Modèle | Top-L/5 long | Top-L long | ROC-AUC long | AP long | Macro F1 | Weighted F1 | Accuracy | E_inf / 1k (gCO2eq) | Protéines/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 650M | 0.2741 | 0.1870 | 0.7797 | 0.1714 | 0.2148 | 0.3603 | 0.3376 | 1.498034e-01 | 1.644 |
| 8M distillé | 0.2301 | 0.1271 | 0.6907 | 0.1230 | 0.1902 | 0.3608 | 0.4079 | 2.998129e-03 | 81.705 |

## Sélection finale et Carbon ROI

- **Paramètres :** 7 434 657 contre 649 474 557 : **−98.855 %**.
- **Top-L/5 long-range :** 83.97 % de la baseline ; top-L long-range : 67.99 %. La parité n’est pas atteinte.
- **E_inf :** **−97.999 %** ; débit **49.70×** supérieur.
- **E_dev final :** 1.373063e-01 gCO2eq, evaluations holdout incluses.
- **Break-even :** **935 protéines**.
- **Carbon ROI à 1M :** **106818.13 %**, selon les estimations CodeCarbon et la normalisation documentée.

Le 8M distillé obtient une accuracy plus élevée que le 650M sur ce holdout, mais un macro-F1 et une ROC-AUC inférieurs. Tous ces résultats sont conservés pour éviter une lecture sélective.

Limites : protéines de 64–128 résidus, un seul holdout de 48 protéines, pas d’AlphaFold/ESMFold complet, estimation CPU-load/TDP sans RAPL, E_inf normalisé depuis un sous-ensemble 12×3. La première acquisition RCSB interrompue est non quantifiée : E_dev est une borne inférieure.
