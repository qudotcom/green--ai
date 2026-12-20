# Protocole V4 pré-enregistré — quantification frugale du 650M et holdout RCSB inédit

Date de pré-enregistrement : 2026-12-20T13:58:06Z.

## Objectif et intégrité

Continuer la boucle après le REVERT V3 sans modifier V1/V2/V3, leurs journaux, leurs checkpoints ou leurs métriques. La tâche reste la prédiction de contacts Cα < 8 Å depuis la séquence seule, sans MSA ni template, avec top-L/5 long-range (séparation ≥ 24) comme métrique principale.

- Les tests trRosetta et CASP16 V3 sont des benchmarks historiques déjà ouverts. Ils ne servent **pas** à sélectionner les variantes V4 et ne seront pas présentés comme une confirmation indépendante.
- La sélection V4 utilise uniquement les 256 protéines de validation trRosetta déterministes déjà définies en V3. Cette validation est un ensemble de développement V4, pas un nouveau test indépendant.
- La confirmation principale utilisera un **nouveau holdout RCSB de 256 protéines**, scellé avant les métriques de prédiction. Les anciens tests V3 pourront être évalués après ce gel uniquement comme résultats secondaires non indépendants.
- Objectif principal : top-L/5 du candidat à au plus 0,02 du 650M float32 sur le nouveau holdout, avec E_inf strictement inférieur. Objectif étendu : égaliser ou battre le 650M sur ce top-L/5.
- Si aucune variante initiale ne satisfait le critère de sélection sur validation, la décision est REVERT et une addenda V4 distincte devra être pré-enregistrée avant toute nouvelle hypothèse. Aucune réduction silencieuse de corpus ou modification post-holdout n’est autorisée.

## Hypothèses initiales fixées

Partir du ESM-2 650M UR50D officiel et de sa tête de régression de contacts publique. Comparer à périmètre et séquence identiques :

1. **FP32** : modèle officiel float32, référence obligatoire.
2. **INT8-ALL** : quantification dynamique qint8 de tous les `torch.nn.Linear`, qconfig PyTorch par défaut.
3. **INT8-FFN** : quantification dynamique qint8 uniquement des projections feed-forward `intermediate.dense` et `output.dense` de chaque couche ; attentions en float32.
4. **INT8-ALL-PC** : quantification dynamique qint8 de tous les `torch.nn.Linear` avec observateur de poids per-channel si cette configuration est disponible dans la version PyTorch installée ; sinon variante déclarée non applicable avant toute métrique.
5. **FP16-WEIGHTS** : quantification dynamique des poids en float16 de tous les `torch.nn.Linear`, activations float32, pour distinguer réduction mémoire et accélération réelle.

La tête de contacts officielle reste en float32 dans toutes les variantes. Le prétraitement reste symétrisation `A + A^T`, APC et régression linéaire + sigmoid. Aucun fine-tuning, aucune calibration sur les labels de validation ou de test n’est autorisé pour ces variantes.

## Sélection sur validation uniquement

- Périmètre : les mêmes 256 validations trRosetta choisies par longueurs triées et `numpy.linspace` en V3.
- Métriques : macro top-L/5 long-range principal, top-L, ROC-AUC et average precision secondaires.
- Coût : benchmark CodeCarbon séquentiel de 12 protéines de validation stratifiées × 3 répétitions, pipeline complet tokenisation + encodeur + APC + tête. Les mêmes protéines et répétitions sont utilisés pour toutes les variantes.
- Éligibilité : perte de top-L/5 ≤ 0,02 par rapport au FP32 et E_inf strictement inférieur au FP32.
- Choix : parmi les variantes éligibles, meilleur top-L/5, puis ROC-AUC, puis E_inf le plus faible. Si aucune n’est éligible, REVERT et addenda requis.
- Équivalence technique : comparer les probabilités FP32/variante sur une séquence smoke et consigner les différences ; une différence de calcul n’est pas automatiquement un échec scientifique, mais toute erreur de pipeline impose correction avant sélection, avec au maximum trois tentatives par variante.

## Nouveau holdout RCSB

- Acquérir des protéines X-ray nouvelles, résolution ≤ 2,0 Å, longueurs 64–512 résidus, en commençant à la page RCSB 1200 puis en avançant par pages de 600 si nécessaire.
- Références d’exclusion : les 12 041 train + 1 505 validation + 1 505 test trRosetta, les protéines V1/V2 déjà utilisées et les 35 séquences CASP16 V3.
- Alignement global edlib Needleman–Wunsch de chaque candidat contre toutes les références. Retenir uniquement une identité maximale strictement < 0,30 et une identité interne < 0,30 entre protéines du holdout.
- Cible : **256 protéines**. Si le nombre est insuffisant après les pages prévues 1200, 1800, 2400 et 3000, documenter le shortfall et pré-enregistrer tout changement de cible avant les métriques ; ne jamais réduire silencieusement le holdout.
- Geler séquences, coordonnées, labels, provenance, hashes et audit d’identité dans `data/holdout_v4/` et commiter ce gel avant les prédictions.
- Évaluation unique après sélection et gel : FP32 et candidat sur les mêmes 256 protéines, macro par protéine ; benchmark CodeCarbon 12 × 3 séquentiel sur un sous-ensemble stratifié commun. Critères principal et étendu identiques à ceux de la sélection.
- Les benchmarks V3 direct/CASP16 sont secondaires et explicitement nommés « non indépendants historiquement ».

## Artefacts et carbone

- Les poids quantifiés 650M dépassent la limite de fichier GitHub de 100 Mo. Ils restent hors Git avec leur SHA-256 ; le script de quantization, la révision du checkpoint public, la configuration et le hash permettent de les régénérer. Ne pas prétendre qu’un artefact absent est livré dans Git.
- Journal V4 séparé : `experiments_v4_log.json`. E_dev V4 inclut acquisition locale, quantification, sélection, évaluation, holdout et figures avec CodeCarbon France. Les coûts de restauration sandbox, installation et téléchargements réseau non mesurés sont déclarés non quantifiés ; aucune valeur inventée.
- E_inf est normalisé depuis 12 × 3 inférences complètes. ROI V4 utilise E_dev V4 et le FP32 650M mesuré dans la même campagne ; le cumul V1+V2+V3+V4 est secondaire.
- Les rôles Researcher, Engineer, Carbon_Auditor et Critic sont exécutés séquentiellement par l’orchestrateur, faute d’outil de sub-agents indépendants.
