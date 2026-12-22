# HotelAI — Sprint 0 | Yasser · Mohammed · Adam

Prototype académique d'assistance au responsable des réservations. Deux fonctions indépendantes et complémentaires :
1. un LLM réellement ajusté (fine-tuning LoRA) qui produit une prédiction binaire `is_canceled` ;
2. un assistant RAG qui répond à partir de procédures hôtelières de démonstration, avec citations.

Le jeu de données Hotel Booking Demand est public, sous CC BY 4.0. Les exemples SFT inclus sont des sérialisations de données tabulaires. Les fichiers Kaggle comprennent deux entraînements LoRA et leurs résultats : V2 est l'adaptateur officiel. Leurs limites et les points de provenance non vérifiables sont présentés dans le rapport. L'API et le RAG restent à réaliser par leurs responsables.

## Démarrage (Windows PowerShell, Python 3.11 recommandé)

```powershell
cd HotelAI_Sprint0
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Les fichiers JSONL de ce sprint sont déjà inclus. Pour les régénérer, placer le CSV original à `data/raw/hotel_bookings.csv` (il n'est pas inclus dans l'archive), puis lancer :

```powershell
.\.venv\Scripts\python.exe -m hotelai.prepare_data
```

macOS/Linux : créer le venv avec `python3 -m venv .venv`, puis utiliser `./.venv/bin/python` dans ces mêmes commandes.

## Répartition

- **Yasser** : préparation des données, fine-tuning LoRA et évaluation comparative ; livraison V2 pour l'intégration.
- **Mohammed** : corpus ouvert de démonstration, retrieval, RAG, évaluation de recherche et de réponses.
- **Adam** : API FastAPI/Pydantic, UI Streamlit, tests et intégration.

Lire [le plan détaillé](docs/PLAN_TRAVAIL.md), [les contrats](docs/CONTRATS.md), [la provenance des données](data/README.md).

## Fine-tuning : état et utilisation

Lire le [guide de fine-tuning](docs/FINE_TUNING.md), le [rapport technique](docs/RAPPORT_YASSER.md) et le [contrat de livraison à Adam](docs/LIVRAISON_ADAM.md). Installer l'environnement CPU selon le contrat. L'adaptateur officiel `models/v2/adapter` est inclus dans Git, pas le modèle de base Qwen ni les checkpoints. Les résultats et configurations sont dans `artifacts/v1` et `artifacts/v2` ; le test final V2 est différent du test initial. L'adaptateur V1 est conservé localement, hors Git. Le [guide Kaggle](docs/KAGGLE.md) et le notebook décrivent le pilote initial, pas la procédure qui a produit V2.

Sur le test final V2 (500 réservations), le rappel des annulations est de 65 %, le F1 macro de 57,04 % et l'accuracy de 60,8 %. Le modèle initial obtient respectivement 0 %, 43,18 % et 76 % sur ce même fichier. V2 détecte davantage d'annulations mais produit 154 fausses alertes ; ce n'est pas un modèle validé en production.

## Organisation Git proposée

Créer un dépôt GitHub nommé HotelAI. Le groupe initialise `main` à partir du starter, puis crée `feature/finetuning`, `feature/rag` et `feature/integration`. Chaque personne travaille dans son propre dossier, pousse ses changements et ouvre une pull request. Ne commettre ni secrets, ni checkpoints volumineux, ni CSV brut inutilement. Aucun dépôt distant n'a été créé par ce starter.

## Périmètre

Projet pédagogique, pas système hôtelier validé en production. Les procédures du RAG sont fictives et ne décrivent aucun hôtel réel. Le LLM ne décide pas d'annuler une réservation. La prédiction n'est pas une probabilité calibrée.
