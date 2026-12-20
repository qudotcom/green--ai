# Green AI V3 — contacts de novo trRosetta & CASP16

**Décision Critic : REVERT** — candidat `supervised_150M` epoch 5, encodeur `esm2_150M`.

Prédiction de contacts Cα < 8 Å depuis la séquence seule, sans MSA ni template. Métrique principale : top-L/5 avec séparation de séquence ≥ 24.

## Comparaison directe — 256 protéines test trRosetta

| Modèle | Top-L/5 | Top-L | ROC-AUC | AP | E_inf / 1k (g) | Protéines/s | Paramètres |
|---|---:|---:|---:|---:|---:|---:|---:|
| ESM-2 8M officiel | 0.2581 | 0.1517 | 0.6865 | 0.1011 | 5.007482e-02 | 4.868 | 7 409 202 |
| ESM-2 35M officiel | 0.4569 | 0.2715 | 0.7956 | 0.2144 | 1.061710e-01 | 2.289 | 33 269 762 |
| ESM-2 150M officiel | 0.6315 | 0.3947 | 0.8702 | 0.3448 | 2.841822e-01 | 0.860 | 147 729 202 |
| Candidat supervised_150M epoch 5 | 0.6153 | 0.3939 | 0.8802 | 0.3388 | 2.874611e-01 | 0.849 | 147 729 202 |
| ESM-2 650M officiel | 0.7606 | 0.4928 | 0.9166 | 0.4526 | 5.486792e-01 | 0.446 | 649 401 642 |

## CASP16 — macro primaire sur 16 cibles natives uniques

| Modèle | Top-L/5 | Top-L | ROC-AUC | AP | E_inf / 1k (g) | Protéines/s |
|---|---:|---:|---:|---:|---:|---:|
| ESM-2 8M officiel | 0.1511 | 0.0816 | 0.7651 | 0.0623 | 5.007482e-02 | 4.868 |
| ESM-2 35M officiel | 0.2891 | 0.1572 | 0.8366 | 0.1462 | 1.061710e-01 | 2.289 |
| ESM-2 150M officiel | 0.4231 | 0.2195 | 0.8666 | 0.2115 | 2.841822e-01 | 0.860 |
| Candidat supervised_150M epoch 5 | 0.4021 | 0.2232 | 0.8745 | 0.2056 | 2.874611e-01 | 0.849 |
| ESM-2 650M officiel | 0.4700 | 0.2580 | 0.8762 | 0.2685 | 5.486792e-01 | 0.446 |

## Périmètres supplémentaires du candidat figé

- Test trRosetta complet, 1 505 protéines : top-L/5 **0.6618**, top-L **0.4194**, ROC-AUC **0.8854**, AP **0.3557**.
- Validation complète après sélection, 1 505 protéines : top-L/5 **0.6681**, ROC-AUC **0.8858**. Aucun tuning après cette lecture.

## Critères pré-enregistrés

- Différence top-L/5 contre 650M : test direct **-0.1453**, CASP16 **-0.0680** (succès si ≥ −0,02 sur les deux).
- E_inf inférieur au 650M : **True** ; critère principal : **False**.
- Critère étendu (égaler/battre le 650M sur au moins un périmètre) : **False**.

## Carbone et ROI

- E_dev V3 mesuré : **1.730840e+00 gCO2eq** ; cumul V1+V2+V3 : **2.193044e+00 gCO2eq**.
- E_inf candidat / 650M : **2.874611e-01 / 5.486792e-01 gCO2eq par 1 000 inférences**.
- ROI V3 : break-even **6 626 inférences**, Carbon ROI à 1M **14991.98 %**.
- ROI cumulé secondaire : break-even **8 395**, Carbon ROI à 1M **11811.21 %**.

Le journal `experiments_v3_log.json` fait autorité : il ajoute le coût de génération de ce rapport, postérieur à son snapshot numérique. E_dev inclut les benchmarks selon la convention conservative du dépôt ; E_inf est aussi normalisé séparément et les deux grandeurs ne sont pas des totaux physiques indépendants à additionner.

## Sélection sur validation uniquement

| Rang | Expérience | Epoch | Top-L/5 | ROC-AUC | Protéines train |
|---:|---|---:|---:|---:|---:|
| 1 | supervised_150M | 5 | 0.6774 | 0.8851 | 4 096 |
| 2 | supervised_150M | 20 | 0.6771 | 0.8847 | 4 096 |
| 3 | supervised_150M | 10 | 0.6755 | 0.8888 | 4 096 |
| 4 | supervised_35M | 10 | 0.5116 | 0.8327 | 12 041 |
| 5 | supervised_35M | 20 | 0.5101 | 0.8316 | 12 041 |
| 6 | distill_35M_from_650M | 10 | 0.5100 | 0.8318 | 12 041 |
| 7 | distill_35M_from_650M | 5 | 0.5099 | 0.8257 | 12 041 |
| 8 | supervised_35M | 5 | 0.5099 | 0.8270 | 12 041 |
| 9 | distill_35M_from_650M | 20 | 0.5088 | 0.8308 | 12 041 |
| 10 | supervised_8M | 10 | 0.2975 | 0.7501 | 12 041 |
| 11 | supervised_8M | 5 | 0.2956 | 0.7471 | 12 041 |
| 12 | supervised_8M | 20 | 0.2927 | 0.7493 | 12 041 |

## Identité CASP16 contre le train

- 22 séquences uniques et 35 lignes comparées aux **12 041** protéines train par alignement global edlib.
- Sous-groupe identité < 0,30 : **12/16 cibles** et **19/35 lignes**.
- L’identité de séquence ne prouve pas l’indépendance structurale ou évolutive. Le résultat CASP complet reste primaire ; aucun claim « sans homologue » n’est fait pour l’ensemble.

## Livrables

- [Rapport JSON](v3_final_report.json), [métriques par protéine](v3_per_protein_metrics.csv), [métriques agrégées](v3_metrics.csv).
- [Performance et ROI carbone PNG](v3_performance_carbon_roi.png), [SVG](v3_performance_carbon_roi.svg).
- [Sélection validation PNG](v3_validation_selection.png), [SVG](v3_validation_selection.svg).
- [Journal des expériences](../experiments_v3_log.json), [protocole](../PROTOCOL_V3.md), [audit d’identité](v3_casp16_identity_audit.json).

## Limites

- Ce n’est ni AlphaFold ni ESMFold complet : la tâche est la prédiction de contacts/distogrammes binaires Cα < 8 Å depuis la séquence.
- Le 150M supervisé utilise 4 096 protéines et la distillation 650M → 35M un sous-ensemble professeur de 1 024 protéines, comme pré-enregistré ; ils ne sont pas présentés comme entraînés sur tout le corpus pour ces composants.
- CASP16 contient 35 lignes vérifiées mais seulement 16 cibles natives uniques ; les doublons sont secondaires. Seules les lignes validées contre les PDB natifs sont utilisées.
- CodeCarbon estime la puissance CPU par CPU-load/TDP sans RAPL. E_inf est normalisé depuis 12 protéines × 3 répétitions, pas 1 000 inférences littérales. Les coûts non quantifiés font d’E_dev une borne inférieure.
- Aucun ajustement n’est permis après l’ouverture du test ou de CASP16, même en cas d’échec.
