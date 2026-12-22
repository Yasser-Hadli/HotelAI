# Rapport technique — partie Yasser

## Données et limites de provenance

Les données proviennent du jeu Hotel Booking Demand distribué sur [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), associé à Nuno Antonio, Ana de Almeida et Luis Nunes, « Hotel booking demand datasets », *Data in Brief* (2019), [DOI 10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126). Les métadonnées de l'API Kaggle indiquent Attribution 4.0 International (CC BY 4.0) ; [l'article original](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) indique également cette licence. Le manifeste du projet attribue au CSV source 119 390 lignes et indique son SHA-256, mais le CSV n'est pas disponible pour le contrôler ou vérifier les labels.

Le script de préparation initial calcule la date estimée de réservation à partir de la date d'arrivée et du délai, supprime les lignes CSV intégralement identiques, exclut du train et de la validation les issues non encore connues à la coupure suivante et ne conserve que 12 caractéristiques dans le prompt. La classe 1 désigne une annulation ou une non-présentation. Le statut final, sa date, la chambre assignée et d'autres variables postérieures ou ambiguës sont exclus des entrées. Sans instantané des variables disponibles à la réservation ni CSV, l'absence complète de fuite et la chronologie réelle des issues ne peuvent pas être garanties. Une ligne identique n'est pas nécessairement une réservation identique.

La version initiale comporte 3 000 exemples train (2 156 classe 0, 844 classe 1), 500 validation (298/202) et 500 test initial (359/141). V2 utilise 3 000 exemples train rééquilibrés à 1 500/1 500, provenant des exemples du train initial avec sélection et répétitions ; validation est inchangée. Tous les exemples distincts du train équilibré figurent dans le train initial, et 656 occurrences s'ajoutent aux fréquences initiales. Le script et la graine exacts de cette opération ne figurent pas dans l'archive. Le test final est un autre fichier de 500 exemples (380/120) : aucun prompt identique n'a été trouvé avec le train initial, le train rééquilibré, la validation ou le test initial. Ses dates estimées sont dans la période test initiale, du 1er février au 27 août 2017. Cela ne démontre ni son origine précise, ni l'absence de toute fuite ou sélection ; ce n'est pas un test externe revendiqué. Les résultats V1 et V2 portent sur deux tests distincts et ne se comparent donc pas directement.

## Entraînement et preuves disponibles

Le pipeline est un fine-tuning supervisé Qwen/Qwen2.5-0.5B-Instruct avec PEFT/LoRA sur q_proj et v_proj. Le template masque la loss hors réponse assistant. Les fichiers de configuration et journaux rapportent 540 672 paramètres entraînables, r=8, alpha=16, dropout 0,05, graine 42, Tesla T4 et PyTorch 2.5.1+cu124. V1 utilise 1 epoch et V2 utilise 2 epochs, learning rate 0,0002 et batch effectif 8. Pour V2, les journaux rapportent 750 étapes, une loss moyenne d'entraînement de 0,06471 et une loss de validation de 0,04963 en fin d'entraînement. Ils constituent des traces d'exécution importées, pas une reproduction locale de l'entraînement.

L'empreinte SHA-256 des poids V2 finaux correspond à celle du checkpoint 750 et diffère de celle du checkpoint 375 ; les poids V1 diffèrent également. La configuration d'adaptateur déclare le modèle de base Qwen attendu, sans révision précise : la version exacte des poids de base employés à Kaggle n'est pas attestée dans l'archive.

L'ouverture des fichiers `safetensors` V1 et V2 a permis de lire, pour chacun, 96 tenseurs totalisant 540 672 paramètres, tous finis et non nuls. Cette inspection vérifie l'intégrité structurelle des poids, mais ne remplace pas le chargement et une prédiction avec le modèle de base.

Le 22 décembre 2026, V2 a été chargé avec succès sur CPU Windows, Python 3.11, PyTorch 2.5.1+cpu, Transformers 4.46.3 et PEFT 0.13.2, avec la révision locale de Qwen `7ae557604adf67be50417f59c2c2f167def9a775`. Trois réservations synthétiques ont produit les réponses JSON valides 0, 1 et 0 (`python -m finetuning.smoke_cpu`). Ce contrôle fonctionnel ne reproduit pas les métriques Kaggle et ne prouve pas que cette révision était celle du modèle de base utilisé à l'entraînement.

## Résultats enregistrés

Les métriques ci-dessous sont extraites des JSON de `artifacts/v2` ; le code contrôle leur cohérence avec les matrices enregistrées, mais l'archive ne contient pas de prédictions individuelles permettant de recalculer les matrices depuis les sorties brutes.

| Ensemble | Modèle | Accuracy | Précision 1 | Rappel 1 | F1 1 | F1 macro | JSON valide |
|---|---|---:|---:|---:|---:|---:|---:|
| Validation, 500 | V2 | 78,2 % | 71,83 % | 75,74 % | 73,73 % | 77,55 % | 100 % |
| Test final, 500 | Qwen original | 76 % | 0 % | 0 % | 0 % | 43,18 % | 100 % |
| Test final, 500 | V2 | 60,8 % | 33,62 % | 65 % | 44,32 % | 57,04 % | 100 % |

Sur le test final, V2 présente TN=226, FP=154, FN=42 et TP=78 ; aucune sortie invalide n'est enregistrée. La baseline majoritaire déterminée sur train et le modèle original prédisent ici tous les deux la classe 0, avec 76 % d'accuracy. V2 détecte plus d'annulations et améliore le F1 macro, mais réduit l'accuracy de 15,2 points et produit beaucoup de fausses alertes : 154 réservations honorées sur 380 sont prédites annulées, et environ un tiers des alertes positives sont correctes. La comparaison concerne ce fichier, sa distribution et cette procédure ; elle ne prouve pas une performance future.

La métrique de classe 1 vaut zéro lorsque son dénominateur est nul. Les sorties invalides sont incluses dans le dénominateur et comptent comme erreurs ; la matrice du script possède une colonne « invalid ». Les réservations proviennent de deux hôtels et de données historiques : dérive temporelle, pratiques locales, rééquilibrage et biais de sélection peuvent limiter la généralisation. Ce prototype ne doit pas décider seul d'une annulation et ne fournit pas de probabilité calibrée.
