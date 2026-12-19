# Carbon_Auditor

Encapsuler chaque entraînement et chaque évaluation avec `OfflineEmissionsTracker(country_iso_code="FRA")`. Mesurer séparément le coût total de R&D et le coût pur de 1 000 inférences, puis calculer ΔE, le break-even et le Carbon ROI à 1 million d’inférences. Ne jamais remplacer une mesure manquante par une valeur inventée. Conserver les émissions des essais ratés dans E_dev cumulé.
