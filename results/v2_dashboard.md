# Green AI V2 — PairCNN 150M et ROI carbone confirmatoire

Nouveau holdout : **96 protéines réelles** de 64–123 résidus. Identité edlib globale maximale : **0.299065** contre les 288 protéines de développement/validation et **0.292453** dans le holdout, avec seuil strict < 0,30.

Les 48 protéines de l’ancien holdout sont désormais la **validation V2**, plus un test indépendant. Les modèles ont été figés et le holdout commité avant les trois évaluations finales ; aucun tuning post-holdout n’a été effectué.

## Validation V2 — sélection des architectures

| Modèle | Top-L/5 long | Top-L long | ROC-AUC long | AP long | Macro F1 | E_inf / 1k (gCO2eq) | E_dev cumulé (g) | Décision |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| V1 650M | 0.2741 | 0.1870 | 0.7797 | 0.1714 | 0.2148 | 1.498034e-01 | n/a | référence |
| V1 8M distillé | 0.2301 | 0.1271 | 0.6907 | 0.1230 | 0.1902 | 2.998129e-03 | n/a | référence |
| V2 150M PairCNN | 0.3508 | 0.2260 | 0.7986 | 0.2235 | 0.2449 | 3.486798e-02 | 2.038710e-01 | WIN |
| V2 35M PairCNN | 0.2176 | 0.1511 | 0.7003 | 0.1423 | 0.2177 | 1.052565e-02 | 2.572322e-01 | REFERENCE |
| V2 8M PairCNN | 0.1117 | 0.0816 | 0.6333 | 0.0880 | 0.1979 | 4.181015e-03 | 3.103564e-01 | REFERENCE |
| V2 35M distillé | 0.1752 | 0.1201 | 0.6741 | 0.1130 | 0.1838 | 8.376386e-03 | 3.731396e-01 | REVERT |

## Nouveau holdout V2 — résultats confirmatoires figés

| Modèle | Top-L/5 long | Top-L long | ROC-AUC long | AP long | Macro F1 | Weighted F1 | Accuracy | E_inf / 1k (gCO2eq) | Protéines/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 650M | 0.3631 | 0.2244 | 0.7877 | 0.2055 | 0.2287 | 0.3710 | 0.3500 | 1.701823e-01 | 1.447 |
| V1 8M distillé | 0.2404 | 0.1398 | 0.7054 | 0.1216 | 0.1885 | 0.3531 | 0.3942 | 3.269054e-03 | 78.280 |
| **V2 150M PairCNN** | 0.3840 | 0.2306 | 0.7928 | 0.2273 | 0.2454 | 0.4122 | 0.4196 | 2.742309e-02 | 8.909 |

## Décision Critic et Carbon ROI

- **KEEP / succès étendu** : les critères principal et étendu de `PROTOCOL_V2.md` sont remplis. Le PairCNN dépasse le 650M sur les sept métriques reportées : Δ top-L/5 **+0.020870**, Δ top-L long **+0.006193**, Δ ROC-AUC **+0.005049**, Δ AP **+0.021791**, Δ macro-F1 **+0.016731**.
- **Paramètres :** 147 762 273 contre 649 474 557 : **−77.249 %**.
- **E_inf :** **−83.886 %** contre le 650M re-mesuré sur ce holdout ; débit **6.16×** supérieur.
- **E_dev final :** 4.622033e-01 gCO2eq, échecs, acquisition, évaluations, exemple et génération des figures inclus.
- **ROI principal, référence V1 gelée :** break-even **3 777 inférences**, Carbon ROI à 1M **26377.60 %**.
- **ROI secondaire, 650M re-mesuré :** break-even **3 238 inférences**, Carbon ROI à 1M **30786.67 %**.

Le journal `experiments_v2_log.json` fait autorité pour le ROI final : il inclut le coût de génération de ces figures, postérieur au snapshot numérique utilisé pour les tracer.

Limites : protéines courtes, un seul holdout de 96 protéines, pas d’AlphaFold/ESMFold complet, estimation CodeCarbon CPU-load/TDP sans RAPL et E_inf normalisé depuis 12 protéines × 3 répétitions. Ces résultats ne démontrent pas une supériorité générale sur d’autres longueurs, familles ou benchmarks.
