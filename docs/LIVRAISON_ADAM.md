# Contrat de livraison à Adam

L'interface Python est `predict(booking: dict) -> dict`. Elle charge et met en cache Qwen/Qwen2.5-0.5B-Instruct et l'adaptateur V2, par défaut dans `models/v2/adapter` à la racine du projet. Le dossier est résolu indépendamment du répertoire courant. Le premier chargement nécessite les poids du modèle de base dans le cache Hugging Face ou une connexion Internet. Le résultat est un dictionnaire contenant exactement `is_canceled`, entier 0 ou 1. Aucun score ou probabilité n'est fourni. Le modèle de base seul n'est pas un substitut automatique à l'adaptateur.

Les 12 champs requis sont `hotel`, `arrival_date`, `lead_time`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `meal`, `market_segment`, `distribution_channel`, `reserved_room_type`. Tous sont obligatoires ; `children` peut être `None`, les nombres sont des entiers non négatifs et `arrival_date` suit strictement `YYYY-MM-DD`. Les autres valeurs sont des chaînes non vides. Aucun champ supplémentaire n'est accepté. Voir le contrat HTTP dans [CONTRATS.md](CONTRATS.md).

## Installation Windows CPU, Python 3.11

Depuis la racine du projet dans PowerShell :

```powershell
py -3.11 -m venv .venv-cpu
.\.venv-cpu\Scripts\python.exe -m pip install --upgrade pip
.\.venv-cpu\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
.\.venv-cpu\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv-cpu\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-cpu\Scripts\python.exe -m finetuning.verify_artifacts
.\.venv-cpu\Scripts\python.exe -m finetuning.smoke_cpu
```

Le pilote Intel UHD n'est pas utilisé : l'inférence passe par le CPU. Ne pas installer le profil GPU pour cette utilisation. L'adaptateur V2 est inclus dans Git à `models/v2/adapter` ; les poids du modèle de base sont téléchargés séparément. Le vérificateur SHA-256 utilise par défaut le manifeste des fichiers partageables ; pour contrôler aussi les fichiers locaux non publiés (adaptateur V1 et checkpoints), exécuter `python -m finetuning.verify_artifacts --manifest artifacts/sha256.json`. Les dépendances directes sont fixées ; les dépendances transitives ne sont pas intégralement verrouillées. Les instructions de cette livraison exigent également `hotelai/`, `finetuning/` et `requirements-cpu.txt`.

## Appel

```python
from finetuning.predict import predict

booking = {
    "hotel": "City Hotel", "arrival_date": "2017-07-15", "lead_time": 30,
    "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
    "adults": 2, "children": 0, "babies": 0, "meal": "BB",
    "market_segment": "Online TA", "distribution_channel": "TA/TO",
    "reserved_room_type": "A",
}
print(predict(booking))
```

Pour la réservation ci-dessus, l'exécution CPU réelle du 22 décembre 2026 avec V2 et la révision locale du modèle de base `7ae557604adf67be50417f59c2c2f167def9a775` a retourné `{"is_canceled": 0}`. Deux autres réservations synthétiques ont retourné 1 et 0 ; elles sont reproductibles avec `python -m finetuning.smoke_cpu`. Ces exemples ne sont pas des mesures de performance ni des réponses garanties pour d'autres versions ou réservations. L'API d'Adam doit sérialiser le dictionnaire en JSON et appliquer le contrat HTTP.

`ValueError` signale une entrée invalide ; `ModelUnavailableError` signale un adaptateur ou modèle indisponible (HTTP 503 conseillé) ; `InvalidModelResponseError` signale une sortie générée non conforme (erreur contrôlée). La réponse n'est jamais remplacée silencieusement par une prédiction fictive. Définir `HOTELAI_ADAPTER` avant le premier appel pour utiliser explicitement un autre adaptateur ; après chargement, redémarrer le processus pour changer de modèle ou instancier `Predictor(adapter_path=..., device="cpu")` et réutiliser cette instance. L'inférence CPU peut être lente et exige assez de mémoire pour le modèle complet. Le chargement par défaut utilise CUDA si disponible, sinon CPU.

Le test final montre 154 fausses alertes sur 380 réservations de classe 0 ; la prédiction est une aide expérimentale, pas une décision automatique ni une probabilité calibrée.
