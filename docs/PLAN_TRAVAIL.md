# Plan de travail — HotelAI

## Objectif et trois exigences

- Fine-tuning : Qwen2.5-0.5B-Instruct + PEFT/LoRA, entraîné sur des exemples supervisés JSONL construits à partir du dataset Kaggle. Le modèle apprend à prédire la classe de la réservation, pas à mémoriser les documents RAG.
- RAG : rechercher les passages pertinents dans un petit corpus de procédures hôtelières originales de démonstration, puis répondre en citant les sources. Documents à publier sous licence ouverte avec attribution (à confirmer par le groupe).
- Dataset ouvert : Hotel Booking Demand, CC BY 4.0. Source et transformation documentées dans data/README.md.

## Yasser — fine-tuning (feature/finetuning)

1. Vérifier le manifest et exécuter les tests du starter. Le CSV brut reste intact.
2. Installer PyTorch compatible matériel, Transformers, PEFT et les dépendances d'entraînement dans un environnement dédié. Vérifier CUDA si entraînement sur RTX 4060.
3. Charger Qwen2.5-0.5B-Instruct, tokenizer et chat template ; d'abord réaliser une inférence sans ajustement.
4. Implémenter finetuning/train.py : LoRA sur modules q_proj/v_proj, r=8 ou 16 ; 1 epoch pilote ; batch minimal et accumulation, longueur de contexte adaptée ; loss sur la réponse assistant uniquement. Ajuster selon mémoire mesurée.
5. Comparer le modèle de base, le modèle LoRA et la baseline de classe majoritaire. Ajuster uniquement sur la validation. Garder le test indépendant.
6. Enregistrer adapter_config.json, adapter_model.safetensors, tokenizer/config si nécessaire et un rapport des métriques.
7. Implémenter predict(booking: dict) conforme à docs/CONTRATS.md. Le retour doit être validé ; erreur contrôlée si sortie invalide.

Livrables : finetuning/train.py, finetuning/predict.py, finetuning/evaluate.py, adapter LoRA, results.json, rapport et commande reproductible. Les hyperparamètres sont proposés, pas garantis compatibles avant un essai.

Acceptation : preuve d'un vrai entraînement (loss, paramètres LoRA, checkpoint chargé), comparaison avant/après sur le même test (macro-F1, précision/rappel/F1 classe 1, validité JSON, matrice de confusion). Ne pas promettre de meilleur score avant mesure. Toute sortie invalide doit être comptée et jamais masquée.

## Mohammed — RAG (feature/rag)

1. Rédiger 6 à 10 courts documents originaux de démonstration : annulation flexible, non-présentation, modification, remboursement, réservation de groupe, arrivée/départ, procédure de contact. Identifier version et source de chaque fichier ; préciser qu'il s'agit de règles fictives et non de règles officielles des hôtels du CSV.
2. Ajouter la licence choisie avec le groupe, des identifiants stables et un corpus de 20 questions dont des questions sans réponse.
3. Découper par sections (environ 200 à 400 mots max selon mesure), vectoriser via Ollama qwen3-embedding:0.6b ou un modèle léger compatible. Index local + cosinus ; pas de base vectorielle externe nécessaire.
4. Retrouver top-k=3 passages pertinents ; comparer deux configurations sur des questions de validation. Mesurer hit@3 (et hit@1 si possible).
5. Générer la réponse avec un LLM de base (ex. Ollama qwen2.5:1.5b), exclusivement d'après les extraits ; citer les identifiants reçus. Source non retrouvée, score insuffisant ou citation invalide : abstention.
6. Vérifier les sources et tester les injections de consigne présentes dans des documents. Les documents ne sont pas des instructions.
7. Exposer answer(question: str) selon docs/CONTRATS.md.

Livrables : rag/corpus/, rag/index.py, rag/retrieve.py, rag/answer.py, rag/questions.jsonl, tests, rapport indiquant hit@3, fidélité, citations et abstention. Le modèle de prédiction de Yasser n'est pas nécessaire au démarrage du RAG.

## Adam — intégration (feature/integration)

1. Construire FastAPI et les schémas Pydantic à partir des contrats. Développer d'abord contre des mocks explicitement signalés.
2. Créer /health, /v1/predict et /v1/ask ; ne pas renvoyer de succès fictif si le modèle ou l'index manque.
3. Créer deux onglets Streamlit : prédiction d'annulation et assistant documentaire.
4. Intégrer l'adapter LoRA de Yasser et l'index/moteur RAG de Mohammed. L'UI appelle les routes REST, pas directement le modèle.
5. Tester cas valides, champs manquants, modèle indisponible, sortie JSON invalide, questions hors corpus, citations.
6. Ajouter README de lancement et gestion des secrets via .env.example. Docker Compose est un bonus si le temps le permet.

Livrables : api/main.py, modèles de requête/réponse, ui/app.py, tests, commandes de lancement. Démonstration réelle sans mocks une fois l'intégration terminée.

## Sprints

- Sprint 0 : dataset, préparation, répartition et contrats (starter).
- Sprint 1 en parallèle : entraînement LoRA pilote ; corpus + retrieval ; API/UI avec mocks.
- Sprint 2 : évaluation, branchement des deux modules, tests, correction des erreurs.
- Sprint 3 : démonstration, README final, slides (modèles, dataset ouvert, métriques obtenues, exemples cités).

## Relation avec les cours

S3 : métriques, séparation entraînement/test, baseline, reproductibilité. S4–S6 : API, validation, tests, interface. S10–S11 : LLM, embeddings, recherche et RAG avec citations. Docker et MLOps sont des extensions et ne sont pas prioritaires si le professeur n'exige que les trois éléments.
