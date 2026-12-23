# HotelAI

HotelAI est un prototype académique d'aide au responsable des réservations : il estime une classe d'annulation à partir d'une réservation et prévoit un assistant documentaire distinct. Il ne prend aucune décision sur une réservation.

## Objectifs et architecture

Le projet réunit un dataset ouvert, un fine-tuning réel et un RAG à intégrer. Sur cette branche, l'API, l'interface et la prédiction V2 fonctionnent ; le RAG n'est pas intégré à `dev`. Un travail existe déjà sur `origin/feature/rag` : sa convergence avec le contrat doit être coordonnée avant fusion.

```mermaid
flowchart LR
    U[Utilisateur] --> UI[Streamlit · opérationnel]
    UI --> API[FastAPI · opérationnelle]
    API --> V2[Prédiction LoRA V2 · opérationnelle]
    API -. futur .-> RAG[RAG · en intégration]
    RAG -.-> O[Ollama · futur parcours documentaire]
```

- **Yasser Hadli** : dataset, fine-tuning et intégration générale.
- **Adam Biloul** : API, Streamlit, authentification, tests et déploiement.
- **Mohammed Benhayoun Sadafi** : corpus, recherche, génération, citations et évaluation RAG.

## Données et modèle

[Hotel Booking Demand](https://doi.org/10.1016/j.dib.2018.11.126), de Nuno Antonio, Ana de Almeida et Luis Nunes, est un jeu ouvert ; l'[article original](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) est sous [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) et les données sont fournies avec lui. Le projet utilise aussi la [distribution Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), attribuée dans [data/README.md](data/README.md). Le CSV brut n'est pas inclus. Les JSONL sont des sélections transformées ; la provenance exacte du rééquilibrage et du test final n'est pas entièrement reproductible.

Le modèle `Qwen/Qwen2.5-0.5B-Instruct` a été ajusté par LoRA. L'adaptateur officiel est `models/v2/adapter`, tandis que les poids de base sont téléchargés séparément. `finetuning.predict.predict(booking)` retourne la classe entière `is_canceled` : 0 pour séjour prévu, 1 pour annulation ou non-présentation prévue.

| Test final V2, 500 exemples | Valeur |
|---|---:|
| Accuracy | 60,8 % |
| Précision classe 1 | 33,62 % |
| Rappel classe 1 | 65 % |
| F1 classe 1 | 44,32 % |
| F1 macro | 57,04 % |
| TN / FP / FN / TP | 226 / 154 / 42 / 78 |

Ces résultats historiques sont dans [artifacts/v2/final_test_results.json](artifacts/v2/final_test_results.json), sans prédictions individuelles permettant de recalculer la matrice. La prédiction n'est pas une probabilité calibrée et le modèle produit des fausses alertes. Les données historiques et la sélection limitent sa généralisation ; ce n'est pas un produit validé en production. Voir [le rapport de Yasser](docs/RAPPORT_YASSER.md).

## Installation locale

Python 3.11 et une connexion pour le premier téléchargement de Qwen sont nécessaires. Intel UHD utilise le CPU, pas CUDA. Depuis la racine sous Windows PowerShell :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip check
```

Sur Linux CPU :

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.venv/bin/python -m pip install -r requirements-cpu.txt -r requirements-app.txt
.venv/bin/python -m pip check
```

Sur macOS, utiliser le même venv et `python -m pip install torch==2.5.1 -r requirements-cpu.txt -r requirements-app.txt` ; voir [déploiement](docs/DEPLOIEMENT.md). Les versions directes sont fixées, pas toutes les transitives. Après livraison et validation du RAG, installer aussi son `requirements-rag.txt` dans cet environnement.

## Configuration et lancement

Copier `.env.example` vers `.env` sans écraser un fichier existant ; définir `API_KEY` avec une clé aléatoire longue et privée. Ne jamais la commettre ni l'afficher. `API_URL` cible l'API, `API_TIMEOUT` règle le délai de lecture de l'interface ; `OLLAMA_URL` et `OLLAMA_MODEL` sont destinés au futur RAG. Le fichier `.env` est ignoré par Git.

Depuis deux terminaux à la racine, avec l'environnement activé ou le chemin Python correspondant :

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
python -m streamlit run ui/app.py --server.address 127.0.0.1
```

Ouvrir `http://127.0.0.1:8501` ; la documentation API est sur `http://127.0.0.1:8000/docs`. Les POST `/predict` et `/ask` exigent `X-API-Key`. `/health` vérifie uniquement que le processus API répond, sans charger ni vérifier les modèles. `/ask` renvoie 503 tant que le RAG est absent. Voir [contrats](docs/CONTRATS.md). Le premier appel de prédiction peut être lent ; ajuster `API_TIMEOUT` si nécessaire.

## Docker et tests

Après configuration de `API_KEY` dans `.env` :

```bash
docker compose config --quiet
docker compose up -d --build
docker compose ps
# Après usage, conserve les volumes :
docker compose down
```

Compose expose l'API et l'UI en localhost ; Ollama reste sur le réseau Compose. Le téléchargement initial des images et des modèles peut être volumineux. La construction automatique de l'index à l'arrivée du RAG et le pipeline documentaire complet devront être vérifiés après son intégration. Voir [déploiement](docs/DEPLOIEMENT.md).

```bash
python -m pip check
python -m finetuning.verify_artifacts
python -m pytest -q
# Inférence réelle CPU, avec poids de base disponibles :
python -m finetuning.smoke_cpu
```

Les tests unitaires utilisent des simulations et n'imposent ni téléchargement du modèle ni Ollama. La recette réelle est décrite dans [RECETTE_FINALE.md](docs/RECETTE_FINALE.md).

## Travail en équipe et documentation

`dev` est la branche d'intégration ; travailler sur une branche dédiée et ouvrir une pull request vers `dev`. Coordonner avec le travail RAG déjà présent sur `feature/rag` avant toute nouvelle branche ou fusion. Ne pas commettre les secrets, caches, index générés, CSV brut ou checkpoints.

- [Plan de travail](docs/PLAN_TRAVAIL.md) et [contrats HTTP](docs/CONTRATS.md)
- [Livraison à Mohammed](docs/LIVRAISON_MOHAMMED.md) et [recette finale](docs/RECETTE_FINALE.md)
- [Fine-tuning](docs/FINE_TUNING.md), [livraison modèle](docs/LIVRAISON_ADAM.md), [rapport Yasser](docs/RAPPORT_YASSER.md)
- [Déploiement](docs/DEPLOIEMENT.md) et [provenance des données](data/README.md)
