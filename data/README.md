# Provenance, licence et préparation

Source : Hotel Booking Demand, Nuno Antonio, Ana de Almeida et Luis Nunes, Data in Brief (2019), DOI 10.1016/j.dib.2018.11.126.
Version Kaggle : https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
Licence de la version Kaggle : Creative Commons Attribution 4.0 (https://creativecommons.org/licenses/by/4.0/). Attribution conservée ; les JSONL dérivés constituent une sélection et une transformation du CSV, sous CC BY 4.0.

Le dataset source fourni compte 119 390 lignes et 32 colonnes. Le CSV brut n'est pas inclus dans cette archive ; les JSONL de démonstration le sont.

- 3 000 exemples train, 500 validation, 500 test. Chaque exemple est un prompt de réservation sérialisé et une réponse JSON construite à partir du label CSV.
- La classe 1 inclut les annulations et les no-shows. Ce ne sont pas des annotations LLM.
- Pour le pilote seulement, les 31 994 occurrences de lignes intégralement identiques sont regroupées en une occurrence. En absence d'ID, des réservations distinctes peuvent être regroupées : mesurer aussi la sensibilité sans déduplication si le temps le permet.
- Date de réservation estimée = date d'arrivée moins lead_time. Validation à partir du 1er novembre 2016 ; test à partir du 1er février 2017. Entraînement et validation ne retiennent que les réservations dont le statut final est connu avant la prochaine coupure. Les exemples sont échantillonnés sans équilibrage artificiel avec graine 42.
- Exclusion de la cible et des champs postérieurs ou ambigus dans les entrées, y compris statut, date du statut, chambre assignée, changements, dépôt, stationnement, jours d'attente, requêtes spéciales et tarif ADR.
- Les variables retenues restent issues d'un historique et certaines caractéristiques peuvent avoir été modifiées depuis la création : aucun instantané de création ne permet de garantir l'absence de toutes les fuites. Les performances ne sont pas des garanties de prédiction en production.
- Les données portent sur deux hôtels anciens, et les répartitions peuvent changer dans d'autres établissements.

Voir data/prepared/manifest.json pour les effectifs, dates, labels et empreinte SHA-256. Ne pas utiliser les labels du test pour régler le modèle.
