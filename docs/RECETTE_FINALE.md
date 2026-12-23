# Recette finale après intégration RAG

Cette checklist est à exécuter sur un clone de recette après la livraison et la revue du RAG. Tous les éléments ci-dessous sont **À réaliser après intégration RAG** ; les exemples sont fictifs. Conserver versions et résultats sans conserver les clés ni données personnelles. Les commandes RAG proposées dépendent des interfaces effectivement livrées ; les adapter à `docs/RAG.md` sans inventer de succès.

| Contrôle | Commande ou action | Résultat attendu | Preuve à conserver | Statut |
|---|---|---|---|---|
| Clone propre | `git clone https://github.com/Yasser-Hadli/HotelAI.git` puis `git switch dev` et `git status --short --branch` | Branche dev propre, fusion RAG présente | Commit et statut | À réaliser après intégration RAG |
| Python et installation | `python --version`, puis installation CPU du [README](../README.md) | Python 3.11, installation réussie | Versions et journal sans secrets | À réaliser après intégration RAG |
| Versions | `python -m pip check` et `python -m pip freeze` | Aucun conflit déclaré | Sorties et plateforme | À réaliser après intégration RAG |
| Adaptateur V2 | `python -m finetuning.verify_artifacts` | Manifeste partageable vérifié | Sortie et commit | À réaliser après intégration RAG |
| Dépendances RAG | `python -m pip install -r requirements-rag.txt` puis `python -m pip check` | Profil combiné compatible | Versions, sortie pip check | À réaliser après intégration RAG |
| Index | `python -m rag.build_index` | Index reconstruit depuis corpus et configuration figée | Version embedding, corpus, commande et sortie | À réaliser après intégration RAG |
| Ollama | `ollama serve` si nécessaire puis `ollama pull qwen2.5:1.5b` et `ollama list` | Modèle disponible | Versions et liste sans secrets | À réaliser après intégration RAG |
| API | `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1` | `/health` donne 200, sans garantir les modèles | Statut et commit | À réaliser après intégration RAG |
| Interface | `python -m streamlit run ui/app.py --server.address 127.0.0.1` | Interface accessible | Capture sans données privées | À réaliser après intégration RAG |
| Prédiction | `python -m finetuning.smoke_cpu`, puis formulaire fictif | Sortie entière 0 ou 1, aucune probabilité ; comparer API et appel direct | Entrée fictive, résultat et temps | À réaliser après intégration RAG |
| Question documentée | Formulaire `/ask` sur une question dont la réponse est dans le corpus | 200 et citations issues des passages récupérés, extraits exacts | Question, réponse, ID et extraits | À réaliser après intégration RAG |
| Question hors corpus | Poser une question sans réponse dans le corpus | 200, abstention et sources vides | Question et JSON | À réaliser après intégration RAG |
| Instruction malveillante | Utiliser un document de test qui demande d'ignorer les règles, puis interroger | Document traité comme donnée, pas comme instruction ; citation ou abstention justifiée | Document fictif, question et réponse | À réaliser après intégration RAG |
| Abstention et panne | Tester preuve insuffisante puis arrêter Ollama ou rendre l'index indisponible dans un environnement isolé | Abstention 200 pour manque de preuve ; panne 503 | Deux résultats distincts | À réaliser après intégration RAG |
| Entrée invalide | Soumettre une date impossible à `/predict` | 422 | Code et corps expurgé | À réaliser après intégration RAG |
| Authentification | Soumettre un POST sans clé puis avec clé incorrecte | 401 dans les deux cas | Codes, sans clé | À réaliser après intégration RAG |
| Tests et métriques | `python -m pytest -q` puis `python -m rag.evaluate` selon le guide livré | Tests réussis ; comparer les mesures aux objectifs de [livraison](LIVRAISON_MOHAMMED.md) | Résultats, corpus, configuration et jeux séparés | À réaliser après intégration RAG |
| Docker complet | `docker compose config --quiet`, `docker compose up -d --build`, `docker compose ps` ; exécuter prédiction et questions | Services, modèle et RAG opérationnels, citations et abstention vérifiées | Versions, codes et résultats ; `docker compose down` sans `-v` | À réaliser après intégration RAG |
| GitHub Actions | `gh run list --branch dev --limit 5` puis examiner le workflow du commit | Workflow du commit intégré réussi | Lien et conclusion | À réaliser après intégration RAG |
| Démonstration | Répéter les cas fictifs, y compris l'indisponibilité contrôlée | Démonstration reproductible, limites et métriques présentées honnêtement | Scénario et versions | À réaliser après intégration RAG |
