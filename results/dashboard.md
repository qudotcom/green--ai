# Tableau de bord Green AI

Mesures CodeCarbon hors ligne, intensité France. `E_dev` inclut les entraînements et évaluations réalisés, y compris les hypothèses revertées. `E_inf` est normalisé pour 1 000 inférences.

| Itération | Décision | SNR (dB) | Gain SNR (dB) | Paramètres | E_dev cumulé (gCO2eq) | E_inf / 1k (gCO2eq) | ΔE / 1k (gCO2eq) | Break-even (inférences) | Carbon ROI à 1M |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline lourde | RÉFÉRENCE | 5.511 | 4.364 | 198017 | n/a | 0.000002 | 0 | n/a | n/a |
| 0 | BASELINE | 3.602 | 2.455 | 6345 | 0.000801 | 0.000000 | 0.000001 | 719 038 | 39.07 % |
| 1 | REVERT | 3.740 | 2.592 | 3237 | 0.000972 | 0.000000 | 0.000001 | 890 100 | 12.35 % |
| 2 | WIN | 3.602 | 2.455 | 6345 | 0.001035 | 0.000000 | 0.000001 | 812 681 | 23.05 % |

**Source d’énergie :** codecarbon_cpu_load_tdp_estimate. Les valeurs sont des estimations CodeCarbon en l’absence de RAPL, pas une mesure directe au wattmètre.

Le ROI est calculé à 1 million d’inférences avec `((1000 × ΔE_inf) − E_dev) / E_dev × 100`. Il reste `n/a` si le modèle frugal ne réduit pas les émissions unitaires ou si le dénominateur est nul.
