# Contrats HTTP et Python

Ces exemples illustrent des formats et ne sont pas des résultats d'inférence. Les POST exigent l'en-tête `X-API-Key` correspondant à `API_KEY` ; une clé absente ou incorrecte donne 401. Les objets refusent les champs supplémentaires et les types sont stricts.

## GET /health

Réponse 200 : `{"status":"ok"}`. Il s'agit d'une vérification de vivacité du processus API : elle ne charge ni ne vérifie le modèle V2, l'index, Ollama ou le RAG.

## POST /predict

```json
{
  "hotel": "City Hotel", "arrival_date": "2017-07-15", "lead_time": 30,
  "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
  "adults": 2, "children": 0, "babies": 0, "meal": "BB",
  "market_segment": "Online TA", "distribution_channel": "TA/TO",
  "reserved_room_type": "A"
}
```

Les 12 champs sont obligatoires. `lead_time`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children` et `babies` sont des entiers non négatifs ; seul `children` peut être `null`. `arrival_date` est une date réelle strictement `YYYY-MM-DD`. Les autres champs sont des chaînes contenant un caractère non blanc. Les booléens, chaînes numériques, `is_canceled` et champs supplémentaires sont refusés. La validation réutilise `finetuning.data.booking_prompt` et `FIELDS`.

Sortie illustrative : `{"is_canceled":0}`. La valeur est un entier strict 0 (séjour prévu) ou 1 (annulation ou non-présentation prévue), sans probabilité calibrée.

## POST /ask

Entrée : `{"question":"Que signifie is_canceled ?"}`. La question est une chaîne de 1 à 500 caractères contenant un caractère non blanc ; elle est transmise au service après suppression des espaces en début et fin.

Réponse illustrative :

```json
{
  "answer": "Réponse fondée sur les documents.",
  "sources": [{"id": "02_variables#01", "title": "Variables de réservation", "source": "rag/corpus/02_variables.md", "excerpt": "Extrait exact du document."}],
  "abstained": false
}
```

Abstention normale : `{"answer":"Information insuffisante dans les documents.","sources":[],"abstained":true}`. Les trois champs sont requis. Une réponse normale comporte au moins une source ; une abstention n'en comporte aucune. Chaque source contient exactement `id`, `title`, `source`, `excerpt`, tous des textes non blancs. L'API vérifie la structure, pas la fidélité des extraits au corpus : cette vérification appartient au RAG. Contrat Python et règles de citation : [LIVRAISON_MOHAMMED.md](LIVRAISON_MOHAMMED.md).

## Codes

| Code | Sens |
|---|---|
| 200 | Succès, y compris abstention documentaire normale |
| 401 | Clé absente ou incorrecte |
| 422 | Entrée invalide |
| 502 | Résultat du service non conforme |
| 503 | Modèle, module, index ou service documentaire indisponible ; une erreur inattendue du service reçoit aussi 503 |

Les erreurs publiques n'exposent ni réservation ni détail d'exception. Les journaux distinguent les indisponibilités connues des erreurs inattendues sans inclure les messages d'exception. Un diagnostic plus précis ne vaut pas preuve de disponibilité.
