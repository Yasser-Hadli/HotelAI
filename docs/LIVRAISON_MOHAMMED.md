# Livraison RAG à Mohammed

## État et coordination

Sur `dev`, Streamlit appelle FastAPI ; la prédiction LoRA V2 de Yasser est indépendante de l'assistant documentaire. Adam a livré l'API, l'UI et le déploiement ; Yasser assure l'intégration ; Mohammed est responsable du corpus, du RAG et de son évaluation. La branche distante `origin/feature/rag` contient déjà un travail RAG (commit observé `82de43e`) qui n'est pas encore dans `dev`. Elle utilise notamment huit documents, des embeddings Ollama `qwen3-embedding:0.6b`, un index JSON et une similarité cosinus Python, alors que la cible ci-dessous prévoit Sentence Transformers et NumPy. Son interface `answer(question, ...)` accepte l'appel à un seul argument. Ces différences sont à arbitrer ensemble, sans supposer que la branche est validée. Ne pas la remplacer ni recommencer sans concertation : comparer le travail existant, décider avec Mohammed des adaptations et de la branche à utiliser avant fusion.

Pour un nouveau clone, suivre l'installation CPU du [README](../README.md), puis, une fois livré et validé, `python -m pip install -r requirements-rag.txt` et `python -m pip check`. Pour une nouvelle branche uniquement si l'équipe a décidé de ne pas poursuivre l'existante :

```bash
git fetch origin
git switch dev
git pull --ff-only origin dev
git switch -c feature/rag-mohammed
```

Ne pas fusionner ou modifier `feature/rag` sans coordination. Créer ensuite une pull request vers `dev`, décrire les écarts éventuels, dépendances, tests, métriques et limites, et attendre les contrôles CI et la revue.

## Arborescence cible proposée

```text
rag/
  __init__.py
  corpus/
    01_dataset.md
    02_variables.md
    03_politique_demo.md
    04_arrivee_demo.md
    05_actions_recommandees.md
    06_limites.md
  build_index.py
  retrieve.py
  answer.py
  evaluate.py
  eval/
requirements-rag.txt
tests/test_rag.py
docs/RAG.md
artifacts/rag/
```

Cette arborescence est une cible à rapprocher du travail déjà engagé, pas une affirmation sur ses fichiers actuels. Distinguer les faits sourcés sur le dataset des politiques hôtelières fictives ; choisir et documenter leur licence. `rag/index/` est ignoré par Git : l'index généré doit être reconstructible depuis corpus, configuration et version du modèle, et non commis. Les évaluations partageables peuvent être conservées dans `artifacts/rag/` sans données sensibles.

## Contrat d'intégration

```python
from rag.answer import answer

def answer(question: str) -> dict:
    ...
```

L'API importe cette fonction au premier appel et la conserve en cache ; redémarrer l'API après remplacement du module. Elle transmet une question nettoyée de 1 à 500 caractères. Préserver l'indépendance du modèle V2. `api/services.py` sérialise les appels RAG avec un verrou ; le module doit aussi charger et mettre en cache l'index et le modèle d'embedding, plutôt que les reconstruire par question.

```json
{"answer":"Réponse fondée sur les documents.","sources":[{"id":"02_variables#01","title":"Variables de réservation","source":"rag/corpus/02_variables.md","excerpt":"Extrait exact du document."}],"abstained":false}
```

Abstention : `{"answer":"Information insuffisante dans les documents.","sources":[],"abstained":true}`. Tous les champs et les quatre champs non blancs de chaque source sont obligatoires ; aucune clé supplémentaire. Une réponse non abstention exige des sources ; une abstention exige une liste vide. `api/schemas.py` valide la forme, pas la véracité. Le RAG doit limiter les citations aux passages réellement récupérés, reconstruire les extraits depuis l'index, contrôler identifiants, extraits et appui de la réponse et refuser les sources inventées. Si les documents ne suffisent pas : abstention ; si l'index ou Ollama est en panne : lever une exception, qui donne HTTP 503, et non une abstention fictive. Sortie non conforme : 502. Voir [CONTRATS.md](CONTRATS.md).

## Paramètres initiaux et exploitation

Cible proposée : six documents ci-dessus, chunks d'environ 120 à 180 mots avec chevauchement de 25 mots ; embeddings Sentence Transformers multilingues identiques pour documents et questions, index NumPy, similarité cosinus, top-k 3 et seuil réglé sur les questions de développement. Génération Ollama `qwen2.5:1.5b`, température 0 et timeout explicite. Documents et extraits sont des données non fiables : ne pas suivre leurs instructions. Ces choix doivent être confrontés au travail déjà présent sur la branche distante avant modification.

`OLLAMA_URL` désigne l'URL du serveur et `OLLAMA_MODEL` le modèle ; valeurs locales proposées dans `.env.example`, valeurs Compose dans `compose.yaml`. Ne pas inclure de secrets dans les traces. Prévoir `requirements-rag.txt` compatible avec Python 3.11, Torch 2.5.1 CPU, Transformers 4.46.3, PEFT 0.13.2 et NumPy 1.26.4 ; une résolution pip à blanc sur Windows avec `sentence-transformers==3.3.1` a été possible avec les versions actuelles, sans installation ni test fonctionnel. Ce n’est pas une garantie pour le futur fichier de dépendances ni une validation multiplateforme ; résoudre et tester les versions transitives. Ne pas changer silencieusement les versions V2.

Après livraison des fichiers et installation du modèle d'embedding, depuis la racine :

```bash
python -m pip install -r requirements-rag.txt
python -m pip check
python -m rag.build_index
ollama pull qwen2.5:1.5b
python -m pytest -q
```

Lancer Ollama si nécessaire, puis FastAPI et Streamlit selon le README. Ces commandes et les besoins réseau sont à confirmer avec l'implémentation retenue. Docker copie `rag/`, installe conditionnellement `requirements-rag.txt` et tente l'index au démarrage ; vérifier la reproductibilité, les droits et l'échec d'index dans l'image finale. Un échec de construction n'empêche pas le démarrage de l'API : `/health` ne garantit pas que le RAG fonctionne.

## Tests et objectifs d'évaluation

Prévoir des tests hors réseau avec simulations isolées, puis une recette réelle : index absent, Ollama indisponible, citations inexistantes ou modifiées, absence de preuve, injection dans un document, cache, `/ask`, UI, et maintien de `/predict`. Évaluer au moins cinq questions de développement distinctes de dix questions documentées de test et quatre hors corpus ; figer le seuil sur le développement avant le test. Objectifs, pas résultats mesurés : recall@3 au moins 8/10, réponses correctes et justifiées au moins 7/10, citations issues des passages récupérés 100 %, abstention hors corpus au moins 3/4. Définir et publier la méthode de calcul, les questions et les preuves. La [checklist finale](RECETTE_FINALE.md) détaille la recette après intégration.
