# Green AI V4 — quantification frugale du ESM-2 650M

**Décision Critic : KEEP** — variant `INT8-ALL` sur un nouveau holdout RCSB de 256 protéines.

Tâche : contacts Cα < 8 Å depuis la séquence seule, sans MSA ni template. Métrique principale : top-L/5 long-range (séparation ≥ 24). Il ne s’agit ni d’AlphaFold ni d’ESMFold complet.

## Résultat final indépendant

| Variant | Top-L/5 | Top-L | ROC-AUC | AP | E_inf / 1k (g) | Protéines/s |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 0.6203 | 0.3952 | 0.8869 | 0.3693 | 2.269309e-01 | 1.081 |
| INT8-ALL | 0.6172 | 0.3949 | 0.8875 | 0.3657 | 1.044029e-01 | 2.350 |

## Critères pré-enregistrés

- Différence top-L/5 candidat − FP32 : **-0.003116** ; tolérance ≥ −0,02 : **True**.
- E_inf strictement inférieur : **True** ; réduction : **53.99 %** ; accélération : **2.174×**.
- Critère principal : **True** ; critère étendu (égaler/battre FP32 avec coût inférieur) : **False**.

## Carbone et ROI

- E_dev V4 au snapshot du rapport : **1.392214e+00 gCO2eq** ; cumul V1+V2+V3+V4 : **3.585480e+00 gCO2eq**.
- Gain par 1k inférences : **1.225280e-01 gCO2eq**.
- Break-even V4 : **11 362 inférences** ; Carbon ROI à 1M : **8700.95 %**.
- ROI cumulé secondaire : break-even **29 263**, Carbon ROI **3317.34 %**.

Le journal `experiments_v4_log.json` fait autorité et ajoute le coût de génération de ce rapport, postérieur à son snapshot. E_dev est une borne inférieure : les coûts non finalisés ou réseau ne sont jamais inventés.

## Sélection sur validation, avant ouverture du holdout

| Variant | Top-L/5 | Perte vs FP32 | ROC-AUC | E_inf / 1k (g) | Réduction | Éligible |
|---|---:|---:|---:|---:|---:|---|
| INT8-ALL | 0.7890 | 0.000365 | 0.9112 | 4.769848e-01 | 32.32 % | True |
| INT8-ALL-PC | 0.7848 | 0.004616 | 0.9111 | 4.387380e-01 | 37.75 % | True |

## Holdout et chaîne de conservation

- Source : RCSB PDB/mmCIF X-RAY resolution <= 2.0 Angstrom; official source files parsed directly ; pages RCSB : [1200, 1800, 2400, 3000, 3600, 4200, 4800, 5400, 6000, 6600, 7200, 7800, 8400] ; lignes : **256**.
- Formats sources : PDB **239**, mmCIF **17** ; hashes et URLs dans `proteins.json`.
- Identité globale edlib maximale contre les références : **0.299611** ; identité interne maximale : **0.285714** (seuil strict < 0,30).
- Longueurs min/moyenne/max : **64 / 190.4 / 499** résidus.
- Commit de sélection : `6abdd5409c2ceac3ef25f259db5bac88b573a10a` ; commit du gel holdout : `ae8eeb2b254eac6809ea88574dc58e8b3da36b19`.
- Les tests V3 direct/CASP16 n’ont servi ni à la sélection V4 ni à sa confirmation indépendante.

## Variants abandonnés et incidents

- **INT8-FFN** : Abandoned after three attempts: two OS OOM kills on the 1836-residue validation protein; third attempt invalidated and stopped because its proposed fix touched frozen shared V3 modules.
- **FP16-WEIGHTS** : Three attempts failed; final attempt predicted successfully but was killed during artifact serialization.
- Incident consigné : A short holdout acquisition accidentally overlapped the first INT8-FFN attempt; it was terminated, both attempts were marked unquantified, and no overlapping measurement is used for E_inf.
- Incident consigné : Shared V3 files contact_head.py and model_v3.py were restored; no V1/V2/V3 code, logs, checkpoints or metrics are changed by V4.

## Artefact et limites

- Artefact quantifié : `data/raw/v4_quantized/INT8-ALL.pt`, **653 182 941 octets**, SHA-256 `08354b2d4284978f11cce35726a6d1dcf37149ab96c0c2d4eac8adea495a27e6`. Il dépasse la limite GitHub de 100 Mo : il reste hors Git et est régénérable par le script et la révision publique ; il n’est pas prétendu livré dans Git.
- CodeCarbon France, estimation CPU-load/TDP sans RAPL. E_inf est normalisé depuis 12 protéines × 3 répétitions, pas mesuré sur 1 000 inférences littérales.
- L’identité de séquence < 0,30 ne prouve pas l’indépendance structurale ou évolutive.
- Aucun fine-tuning ni calibration sur les labels de validation/test ; seule la quantification dynamique est évaluée.

## Livrables

- [Rapport JSON](v4_final_report.json), [métriques](v4_metrics.csv), [métriques par protéine](v4_per_protein_metrics.csv).
- [Performance et ROI PNG](v4_performance_carbon_roi.png), [SVG](v4_performance_carbon_roi.svg).
- [Sélection validation PNG](v4_validation_selection.png), [SVG](v4_validation_selection.svg).
- [Journal](../experiments_v4_log.json), [protocole](../PROTOCOL_V4.md), [audit](v4_audit.json).
