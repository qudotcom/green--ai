# Orchestration V4 — rôles et décision

Les rôles Researcher, Engineer, Carbon_Auditor et Critic ont été exécutés séquentiellement par l’orchestrateur. Aucun outil de sub-agents indépendants n’était disponible ; cette limite est explicite et aucun faux appel de sub-agent n’est revendiqué.

## Researcher — hypothèse

Après le REVERT V3 du modèle supervisé 150M, l’hypothèse V4 est de préserver les représentations du ESM-2 650M officiel plutôt que d’entraîner un petit modèle moins précis. La quantification dynamique doit réduire la mémoire, le temps CPU et E_inf avec une perte top-L/5 limitée.

Le protocole `PROTOCOL_V4.md` a fixé avant les mesures FP32, INT8-ALL, INT8-FFN, INT8-ALL-PC et FP16-WEIGHTS, la règle de sélection sur 256 validations, le holdout RCSB de 256 protéines, les seuils et les formules ROI. Son SHA-256 est `9cb2ef1486ed4ae68758e1d3f99ac4099fb7e0d2eaf4edc51ed11d83db3b1e22`.

Après le shortfall de 85/2308 sur les quatre pages initiales, `PROTOCOL_V4_ADDENDUM_HOLDOUT.md` a été commité dans `68e2ed2` avant toute page supplémentaire. Il conserve la cible, les références, le seuil d’identité et les critères scientifiques.

## Engineer — implémentation

- `quantization_v4.py` et `prepare_quantization_v4.py` : conversion, sauvegarde, rechargement, hashes et smoke tests.
- `eval_quantization_v4.py` et `select_quantization_v4.py` : caches, métriques de validation, benchmarks et classement pré-enregistré.
- `data/acquire_page_v4.py` et `data/prepare_holdout_v4.py` : acquisition PDB/mmCIF, parsing direct, audit edlib et gel du holdout.
- `eval_holdout_v4.py` : double verrou Git/hash avant les métriques finales.
- `report_v4.py`, `audit_v4.py` et `update_log_v4.py` : livrables, vérifications et comptabilité.

`eval.py`, les verrous V1/V2 et les fichiers V3 sont restés inchangés dans la version livrée. Un correctif mémoire FFN ayant temporairement touché des modules partagés V3 a été invalidé ; les fichiers ont été restaurés et FFN abandonné sans quatrième tentative. FP16 a également été abandonné après trois tentatives.

Les entrées RCSB sans PDB legacy ont nécessité un fallback vers leur mmCIF officiel. Le parseur lit directement ce format, sans conversion de coordonnées, et consigne la source réelle et son hash.

## Carbon_Auditor — mesures

- CodeCarbon `OfflineEmissionsTracker`, `country_iso_code="FRA"`, estimation CPU-load/TDP sans RAPL.
- Benchmarks séquentiels de 12 protéines × 3 répétitions, pipeline complet tokenisation + encodeur + APC + tête.
- Sélection validation : E_inf FP32 `0,7047445049 g/1k`, INT8-ALL `0,4769848280 g/1k`, INT8-ALL-PC `0,4387379809 g/1k`.
- Holdout final : E_inf FP32 `0,2269309339 g/1k`, INT8-ALL `0,1044029101 g/1k`.
- E_dev V4 final : `1,3927691117 gCO2eq` ; cumul V1–V4 : `3,5860350903 gCO2eq`.
- ROI final recalculé dans `current_carbon_roi` : break-even `11 367` inférences et `8 697,44 %` à 1M ; cumul secondaire `29 267` et `3 316,81 %`.

Une acquisition a accidentellement chevauché la première tentative FFN. Elle a été interrompue, les mesures non séparables ont été marquées non quantifiées et aucun E_inf issu de ce chevauchement n’a été utilisé. Huit mesures non finalisées sont conservées dans le journal ; E_dev est une borne inférieure.

## Critic — Keep / Revert

### Sélection sur validation

INT8-ALL et INT8-ALL-PC sont éligibles. INT8-ALL est retenu car sa perte top-L/5 n’est que `0,0003653922`, contre `0,0046163383` pour INT8-ALL-PC. La règle privilégie d’abord le top-L/5, puis le ROC-AUC, puis E_inf ; elle ne choisit donc pas simplement la variante la moins coûteuse.

Décision commitée dans `6abdd54` avant l’ouverture du holdout.

### Confirmation sur le nouveau holdout

| Contrôle | Résultat | Décision |
|---|---:|---|
| Différence top-L/5 INT8-ALL − FP32 | −0,003115795 | Dans la tolérance ≥ −0,02 |
| E_inf INT8-ALL < FP32 | 0,104403 < 0,226931 | Succès, −53,99 % |
| Débit | 2,3499 contre 1,0807 protéines/s | 2,174× |
| Critère principal | Précision dans la tolérance et coût inférieur | **KEEP** |
| Critère étendu | Égaler/battre le top-L/5 FP32 | **Non atteint** |

Le holdout a été commité dans `ae8eeb2` avant les prédictions. Aucun poids, hyperparamètre, seuil ou script d’évaluation n’a été modifié après cette ouverture. Le tag `iter_4_WIN` marque le KEEP du critère principal, sans prétendre que le critère étendu est réussi.

## Vérification finale

- Suite de non-régression V3 : **23 tests réussis**.
- `audit_v4.py` : **530 contrôles, 0 échec** après correction d’un nom de champ dans le premier script d’audit ; le coût du premier échec est conservé.
- Métriques agrégées recalculées depuis les 256 lignes par protéine.
- Formules E_inf, débit, break-even et ROI recalculées.
- Hashes des 256 sources PDB/mmCIF, du holdout, de la sélection et de l’artefact vérifiés.
- Commits de sélection et de gel antécédents aux évaluations finales.
- Figures PNG/SVG générées deux fois à l’identique et inspectées visuellement ; axes top-L/5 réglés à base zéro pour ne pas exagérer les écarts.
