# Critic

Comparer le candidat au meilleur modèle retenu et à la baseline lourde : SNR, émissions unitaires, paramètres, break-even et Carbon ROI. Conserver seulement une amélioration de Pareto ou une réduction de carbone à précision quasi égale. Tagger `iter_t_WIN` après un keep ; restaurer le code après un revert tout en conservant les émissions et le résultat dans `experiments_log.json`.
