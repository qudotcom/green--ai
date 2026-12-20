# Addendum V4 pré-enregistré — extension du holdout RCSB après shortfall documenté

Date de pré-enregistrement : 2026-12-20T15:25:46Z.

## Faits constatés avant tout addendum

- Protocole parent : `PROTOCOL_V4.md`, SHA-256 `9cb2ef1486ed4ae68758e1d3f99ac4099fb7e0d2eaf4edc51ed11d83db3b1e22`.
- Sélection du modèle déjà figée dans le commit `6abdd54` ; aucun changement de variant, de poids, de tête, de métrique ou de règle de sélection n’est autorisé par cet addendum.
- Page 1200 : 575 candidates parsées, 20 protéines retenues ; échec de préparation journalisé dans `results/raw/v4_holdout_preparation_failed_1200.json`.
- Pages 1200, 1800, 2400 et 3000 : 2 308 candidates parsées, 85 protéines retenues ; échec journalisé dans `results/raw/v4_holdout_preparation_failed_1200_1800_2400_3000.json`.
- Aucune métrique de prédiction FP32 ou candidate n’a été calculée sur ces candidates ou sur un holdout V4. Les audits d’identité et les échecs de cible sont des opérations de constitution du test, pas une évaluation du modèle.

## Extension autorisée

Continuer la même requête RCSB X-ray, résolution ≤ 2,0 Å, longueurs 64–512, triée comme dans le protocole parent, par pages de 600 dans l’ordre 3600, 4200, 4800, …, 10800. Les pages sont acquises par lots de trois, puis un audit combiné de toutes les pages acquises est exécuté. S’arrêter dès qu’un audit combiné peut sceller 256 protéines ; ne pas acquérir de pages supplémentaires après ce gel.

Si la cible de 256 n’est toujours pas atteinte après la page 10800, stopper l’extension, conserver tous les coûts et documenter le shortfall. Toute nouvelle extension ou tout changement de cible exigera un nouvel addendum commité avant toute métrique de prédiction. Il est interdit de réduire silencieusement la cible.

## Règles inchangées

- Cible : 256 protéines ; identité globale edlib Needleman–Wunsch strictement < 0,30 contre chacune des 15 051 séquences trRosetta train/validation/test, des 384 protéines RCSB V1/V2 et des 35 lignes CASP16 V3, et identité interne strictement < 0,30.
- Le parsing lit directement les fichiers PDB ou mmCIF officiels. Pour les entrées sans PDB legacy, le mmCIF officiel est utilisé sans conversion de coordonnées ; le format, l’URL et le SHA-256 de la source réelle sont consignés pour chaque protéine.
- Les 256 premières protéines éligibles dans l’ordre déterministe des candidates sont gelées avec séquences, coordonnées Cα, labels dérivables, provenance, audits et hashes dans `data/holdout_v4/`, puis commitées avant les prédictions.
- Les critères de sélection et de confirmation, les benchmarks 12 × 3, la comptabilité CodeCarbon France et l’interdiction de tuning après ouverture restent ceux du protocole parent.
- Ce document sera passé via `--addenda PROTOCOL_V4_ADDENDUM_HOLDOUT.md` lors de la préparation finale afin que son hash soit scellé dans `data/holdout_v4/manifest.json`.
