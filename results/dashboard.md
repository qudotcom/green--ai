# Tableau de bord Green AI

Mesures CodeCarbon hors ligne, intensité France. `E_dev` inclut les entraînements et évaluations réalisés, y compris les hypothèses revertées. `E_inf` est normalisé pour 1 000 inférences.

| Itération | Décision | SNR (dB) | Gain SNR (dB) | Paramètres | E_dev cumulé (gCO2eq) | E_inf / 1k (gCO2eq) | ΔE / 1k (gCO2eq) | Break-even (inférences) | Carbon ROI à 1M |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline lourde | RÉFÉRENCE | 5.511 | 4.364 | 198017 | n/a | 1.584935e-06 | 0 | n/a | n/a |
| 0 | BASELINE | 3.602 | 2.455 | 6345 | 8.012206e-04 | 4.706391e-07 | 1.114296e-06 | 719 038 | 39.07 % |
| 1 | REVERT | 3.740 | 2.592 | 3237 | 9.719654e-04 | 4.929613e-07 | 1.091974e-06 | 890 100 | 12.35 % |
| 2 | WIN | 3.602 | 2.455 | 6345 | 1.954033e-03 | 3.063537e-07 | 1.278581e-06 | 1 528 283 | -34.57 % |
| 3 | REVERT | 3.740 | 2.592 | 3237 | 3.180749e-03 | 3.154343e-07 | 1.269500e-06 | 2 505 512 | -60.09 % |

## Sélection finale — tous les coûts R&D imputés

- **Modèle :** itération 2, `artifacts/best_model.npz`, 6345 paramètres.
- **SNR :** 3.602 dB ; gain : 2.455 dB.
- **E_dev final :** 3.180749e-03 gCO2eq.
- **E_inf :** 3.063537e-07 ± 2.747174e-09 gCO2eq/1k (moyenne ± écart-type échantillon de trois évaluations à 1 000 répétitions).
- **Break-even final :** 2 487 718 inférences.
- **Carbon ROI final à 1M :** -59.80 %. Une valeur négative signifie que les économies à 1M ne remboursent pas encore toute la R&D mesurée.


**Source d’énergie :** codecarbon_cpu_load_tdp_estimate. Les valeurs sont des estimations CodeCarbon en l’absence de RAPL, pas une mesure directe au wattmètre.

Le ROI est calculé à 1 million d’inférences avec `((1000 × ΔE_inf) − E_dev) / E_dev × 100`. Il reste `n/a` si le modèle frugal ne réduit pas les émissions unitaires ou si le dénominateur est nul.
