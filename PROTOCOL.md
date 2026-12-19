# Protocole pré-enregistré — ESM-2 / distogrammes PDB

Empreinte du benchmark verrouillé : `e746f222574dd0ac371a11820120408f44ce7deeee65c9704d6362736e5bd77c`.

## Données et séparation

- Développement : 240 protéines X-ray, 64–128 résidus, résolution ≤ 2,0 Å ; 168 train, 24 validation, 48 `smoke` réservées aux tests de pipeline.
- Holdout confirmatoire : 48 nouvelles protéines, jamais utilisées pour le smoke test, l’entraînement ou le choix des hyperparamètres.
- Identité edlib globale < 0,30 entre toute paire inter-splits et entre le holdout et les 240 protéines de développement.
- Contacts : distance Cα–Cα < 8 Å. Distogramme : 8 classes `[0,4)`, `[4,6)`, `[6,8)`, `[8,10)`, `[10,12)`, `[12,16)`, `[16,20)`, `[20,∞)` Å.
- Paires de supervision et de métriques medium : séparation de séquence ≥ 6 ; long-range : ≥ 24.

## Modèles et configuration fixe

1. **Baseline lourde** : ESM-2 650M gelé + tête distogramme.
2. **Itération 0** : ESM-2 35M gelé + même tête, référence frugale.
3. **Itération 1** : ESM-2 8M gelé + même tête, référence frugale minimale.
4. **Itération 2** : ESM-2 8M + tête distillée depuis l’itération 0 35M.

Configuration commune : 30 époques maximum, rang 48, MLP caché 64, dropout 0,1, 1 024 paires équilibrées par protéine et par époque, AdamW lr 0,001, weight decay 1e-4, limite 540 s. Distillation : poids 0,5, température 2,0.

Le checkpoint de chaque tête est choisi uniquement sur la validation par `top_l_5_long`, avec `macro_f1` pour départager les égalités. Les 48 protéines `smoke` ne servent à aucun choix formel.

## Décision de l’itération 2

Comparaison à l’itération 1 8M non distillée sur la validation :

- **KEEP** si `top_l_5_long` gagne au moins 0,02 avec une hausse d’`E_inf` ≤ 5 % ;
- ou si `E_inf` baisse d’au moins 10 % avec une perte de `top_l_5_long` ≤ 0,01.

Sinon **REVERT**, en conservant toutes les émissions. Arrêt après l’itération 2.

## Évaluation confirmatoire

Seules la baseline 650M et la sélection finale sont évaluées sur le holdout de 48 protéines. Aucun hyperparamètre ne sera modifié après cette évaluation, quel que soit le résultat.

Métriques : top-L, top-L/2 et top-L/5 medium et long-range, ROC-AUC et average precision long-range par protéine puis moyennées, accuracy, macro/weighted F1 et matrice de confusion 8×8.

## Carbone

- CodeCarbon hors ligne, France, CPU uniquement. Les valeurs sont des estimations CPU-load/TDP en l’absence de RAPL.
- `E_inf` est la moyenne mesurée sur 12 protéines stratifiées × 3 répétitions du pipeline complet encodeur + tête, normalisée linéairement à 1 000 protéines.
- `E_dev` inclut acquisition PDB, préparation, faisabilité, smoke tests, extraction, entraînement, validation et évaluation, y compris les échecs dont le tracker a été sauvegardé.
- La première acquisition RCSB interrompue n’a pas persisté son tracker : son coût est déclaré non quantifié et le total mesuré est donc une borne inférieure.
- Les téléchargements de checkpoints pendant les tests de faisabilité sont documentés en durée mais leur énergie réseau n’est pas mesurée.
