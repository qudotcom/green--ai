# Critic

Comparer le candidat au meilleur modèle retenu et à la baseline 650M sur la validation : top-L/5 long-range, autres métriques top-L, F1, émissions unitaires, paramètres, break-even et Carbon ROI. Appliquer le critère de `PROTOCOL.md` sans ouvrir le holdout. Tagger `protein_iter_t_WIN` après un keep ; restaurer le code après un revert tout en conservant les émissions et le résultat dans `experiments_log.json`.
