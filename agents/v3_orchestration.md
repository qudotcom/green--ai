# Orchestration V3 — compte rendu des quatre rôles

Les rôles ont été exécutés séquentiellement par l’orchestrateur ; aucun outil de sub-agents indépendants n’était disponible. Cette limite est également déclarée dans `experiments_v3_log.json`.

## Researcher — hypothèse et protocole

Hypothèse principale : des régressions logistiques sur les caractéristiques APC des têtes d’attention ESM-2 peuvent améliorer le compromis précision/coût de têtes de contacts de novo, avec distillation éventuelle du 650M vers le 35M.

Le protocole a été figé dans `PROTOCOL_V3.md` avant les métriques de prédiction CASP16 : têtes officielles 8M/35M/150M/650M, candidats supervisés 8M/35M/150M, distillation 650M → 35M, corpus et sous-ensembles, échantillonnage, optimiseur, checkpoints, sélection et critères de succès. Le chercheur n’a pas ouvert le test trRosetta ni les métriques CASP16 pour proposer un ajustement.

## Engineer — implémentation et corrections

Implémentation dans `contact_head.py`, `model_v3.py`, `data/contact_dataset.py`, `extract_features_v3.py`, `train_v3.py` et `eval_v3.py`. `eval.py` et les verrous V1/V2 sont restés inchangés.

L’équivalence streaming/full forward est restée inférieure à `5,07e-7`, puis le calcul APC pairwise a été validé à différence nulle sur le test synthétique. Les scores par paires ont reproduit la tête officielle à `2,4e-7` près et les caractéristiques échantillonnées à `1,5e-8` près.

Une première exécution des tests a détecté l’usage de `.numel()` sur des tableaux NumPy. La correction `.size` a été appliquée au pipeline et aux comptages du rapport avant le commit du candidat et avant tout holdout. Le journal d’échec est conservé dans `results/raw/v3_unit_tests_failed_numpy_numel.json` ; la suite suivante passe **23/23 tests**. Une optimisation de mémoire APC a été validée sans changer la méthode scientifique.

## Carbon_Auditor — mesures et comptabilité

Chaque extraction, optimisation, sélection, évaluation, benchmark, audit d’identité et génération de rapport a un tracker CodeCarbon France persisté. Les échecs mesurés et les trois passages de mise en page des figures sont conservés. Les courts contrôles et opérations administratives sans tracker sont déclarés non quantifiés ; aucune émission n’a été inventée.

Derniers totaux du journal :

- E_dev V3 : **1,7310626425679017 gCO2eq** ;
- cumul V1+V2+V3 : **2,1932659785531503 gCO2eq** ;
- E_inf candidat : **0,28746109738994613 gCO2eq/1 000** ;
- E_inf 650M : **0,5486792415936557 gCO2eq/1 000** ;
- ΔE_inf : **0,26121814420370953 gCO2eq/1 000** ;
- break-even V3 : **6 626,885 inférences** ;
- Carbon ROI V3 à 1M : **14 990,0457 %**.

E_inf vient de benchmarks séquentiels 12 protéines × 3 répétitions. E_dev suit la convention conservative du dépôt : il inclut aussi les benchmarks, qui sont par ailleurs normalisés comme E_inf ; les deux grandeurs ne sont pas additionnées comme des totaux physiques indépendants.

## Critic — sélection et décision finale

Sélection sur 256 validations uniquement : `supervised_150M` epoch 5, top-L/5 **0,677362**, ROC-AUC **0,885088**. Commit `d49c46c`, chain-of-custody `06d00a5` et tag `v3_candidate_selected` poussés avant l’ouverture des holdouts.

Résultats finaux contre le 650M :

- test direct : top-L/5 **0,615331 contre 0,760634**, différence **−0,145303** ;
- CASP16 : top-L/5 **0,402063 contre 0,470035**, différence **−0,067972** ;
- E_inf inférieur : oui ;
- critère principal : **échec** ; critère étendu : **échec**.

Décision : **REVERT**. Le candidat n’est pas promu. Son checkpoint et toutes les métriques négatives sont conservés pour audit et reproductibilité ; aucune nouvelle itération n’a été lancée. Les signaux secondaires — ROC-AUC CASP16 proche du 650M et léger avantage ROC-AUC dans le sous-groupe < 0,30 — sont publiés sans modifier la décision ni servir à un tuning.

Seules des retouches de lisibilité des figures ont été effectuées après les métriques. Les poids, hyperparamètres, seuils, prédictions et valeurs métriques sont inchangés. `audit_v3.py` vérifie les hashes, la chaîne Git, les formules carbone/ROI, les critères et le déterminisme des figures : **364 contrôles, 0 échec**.
