# HotelAI · Intégration d’Adam

L'API expose les routes sans préfixe et utilise des citations structurées. Les contrats actuels figurent dans [CONTRATS.md](CONTRATS.md). La branche distante `feature/rag` contient un travail non encore intégré à `dev` ; coordonner sa convergence avec [la livraison RAG](LIVRAISON_MOHAMMED.md).

## Démarrage Windows PowerShell

Depuis la racine avec Python 3.11 :

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m finetuning.verify_artifacts
.\.venv\Scripts\python.exe -m pytest -q
```

Copier `.env.example` vers `.env` sans écraser un fichier existant et y définir une clé `API_KEY` privée. Dans deux terminaux à la racine :

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
.\.venv\Scripts\python.exe -m streamlit run ui/app.py --server.address 127.0.0.1
```

## Démarrage local sur macOS Apple Silicon

Depuis la racine, avec Python 3.11. Si le dossier .venv existe déjà, commencer à la deuxième ligne. Les versions directes sont fixées dans les fichiers requirements. Le profil CPU de Yasser reste inchangé.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 -r requirements-cpu.txt -r requirements-app.txt
if [ -f requirements-rag.txt ]; then python -m pip install -r requirements-rag.txt; fi
python -m pip check
python -m finetuning.verify_artifacts
python -m pytest -q
```

Pour un nouveau clone, créer une clé locale une seule fois. Cette commande conserve un éventuel fichier existant.

```bash
if [ ! -e .env ]; then
  (umask 077; python -c 'import secrets; print("API_KEY=" + secrets.token_hex(32))' > .env)
fi
```

Le fichier .env reste hors Git. Ne pas partager sa valeur. Le serveur refuse une clé vide. Lancer les deux commandes suivantes dans deux terminaux à la racine du projet.

```bash
.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

```bash
.venv/bin/python -m streamlit run ui/app.py --server.address 127.0.0.1
```

Ouvrir [Streamlit](http://127.0.0.1:8501) ou [Swagger](http://127.0.0.1:8000/docs). Streamlit transmet la clé côté serveur. Dans Swagger, utiliser Authorize pour les POST. Le premier appel télécharge environ 1 Go de poids Qwen. Augmenter API_TIMEOUT dans .env si les 180 secondes par défaut ne suffisent pas. Redémarrer les services après modification. Arrêter avec Ctrl+C.

## Comment circulent les données

- GET /health confirme uniquement que FastAPI répond.
- POST /predict reçoit exactement les douze champs de FIELDS. Le formulaire lit les catégories de data/prepared/train.jsonl et convertit la date en ISO. Le champ children peut valoir null. Pydantic et booking_prompt vérifient les données. Un verrou protège le cache du prédicteur V2. La classe 0 indique un séjour prévu, la classe 1 une annulation ou absence prévue. Les fausses alertes restent possibles. Aucune action automatique sur les réservations.
- POST /ask reçoit une question de 1 à 500 caractères. Le service importe rag.answer.answer au premier usage. La mise en cache de l’index relève de ce module. Chaque source doit contenir id, title, source et excerpt. Une abstention valide renvoie 200 et une liste vide.
- Les erreurs donnent 401 pour la clé, 422 pour les entrées, 502 pour une sortie non conforme et 503 pour un service indisponible. Les tests simulent les services uniquement dans tests/. Aucun résultat de secours en production.

## Assistant documentaire

Sur cette branche avant intégration, rag/ contient seulement .gitkeep. Après intégration du travail de Mohammed, vérifier le contrat, installer requirements-rag.txt et lancer Ollama localement avec `ollama serve` si nécessaire. Dans un autre terminal, exécuter `ollama pull qwen2.5:1.5b` puis `.venv/bin/python -m rag.build_index`. Redémarrer FastAPI. Le modèle utilisé par Ollama est distinct du modèle de prédiction.

## Docker Compose

```bash
docker compose config --quiet
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:1.5b
docker compose ps
.venv/bin/python scripts/recette_adam.py
docker compose down
```

Libérer les ports locaux avant le démarrage ou définir API_PORT et UI_PORT. Adapter API_URL pour le script en cas de changement. Les volumes conservent les téléchargements. Ollama reste interne à Compose. L’image API copie rag/ et l’adaptateur V2. La validation Compose, la construction des images, leur démarrage, une prédiction réelle et un RAG complet sont des vérifications distinctes ; ne pas déduire les dernières des premières. La santé indique uniquement la vivacité de l’API. Au démarrage, elle tente de construire l’index si le module est présent. Après intégration du corpus, reconstruire les images et contrôler les citations et l’abstention.

## Vérifications

La commande `.venv/bin/python scripts/recette_adam.py` effectue six requêtes réelles sur une réservation fictive et deux questions. Elle sort avec le code 1 tant que la recette est incomplète. Les fichiers JSONL dans recette-adam donnent l’heure UTC, la révision, le statut HTTP et la réponse. Les tests unitaires restent indépendants des poids.

Le workflow GitHub Actions cible Ubuntu et Python 3.11 sur push vers dev ou feature/integration-adam et sur pull request vers dev. Pour imposer sa réussite avant fusion, le propriétaire du dépôt doit rendre le contrôle tests obligatoire dans les règles de dev.

## Compte rendu du 23 décembre 2026

Révision testée `cd85a44` sur macOS arm64, Python 3.11.18 et Torch 2.5.1. Le modèle Qwen/Qwen2.5-0.5B-Instruct est en révision `7ae557604adf67be50417f59c2c2f167def9a775`. Les poids de base ont été téléchargés dans le cache local puis réutilisés dans le volume Docker. Les 24 fichiers du manifeste ont passé la vérification. Les trois exemples de finetuning.smoke_cpu donnent 0, 1, 0.

| Essai réel | macOS | Docker Linux arm64 |
|---|---|---|
| Santé | 200 | 200 |
| Prédiction sans clé | 401 | 401 |
| Date du 30 février | 422 | 422 |
| Réservation d’exemple V2 | 200, classe 0 en 3,69 s | 200, classe 0 en 5,90 s |
| Question documentaire | 503 | 503 |
| Question hors corpus | 503 | 503 |

Ces durées concernent un seul appel par environnement, hors téléchargement. La classe 0 est une prédiction sur un exemple fictif. Les [réponses macOS](recette-adam/mac.jsonl) et [réponses Docker](recette-adam/docker.jsonl) conservent les échecs documentaires.

Les 47 tests locaux passent, dont 28 tests API et 6 tests Streamlit. Un avertissement de dépréciation Starlette/AnyIO subsiste. Les tests de citations et d’abstention utilisent des simulations. Les formulaires Streamlit ont aussi été soumis avec AppTest aux véritables API locale et conteneurisée. Les dépendances ont passé pip check sur le Mac et dans les deux images.

Compose a été validé et les deux images construites. Commande partielle exécutée avec les ports 18000 et 18501 pour éviter le serveur local déjà actif.

```bash
API_PORT=18000 UI_PORT=18501 docker compose -p hotelai-adam up -d --no-deps api ui
docker compose -p hotelai-adam down
```

Les conteneurs de test ont été arrêtés en conservant les volumes. Ollama et le pipeline documentaire restent à valider quand le RAG sera disponible. Aucun push, aucune exécution GitHub Actions et aucune modification des règles de branche.
