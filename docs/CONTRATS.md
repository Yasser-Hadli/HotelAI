# Contrats communs avant développement en parallèle

Les exemples ci-dessous sont des formats attendus, pas des résultats d'inférence.

## POST /v1/predict

Entrée (correspond au prompt de fine-tuning ; boîtier de validation à créer avec Pydantic) :
```json
{
  "hotel": "City Hotel",
  "arrival_date": "2017-07-15",
  "lead_time": 30,
  "stays_in_weekend_nights": 1,
  "stays_in_week_nights": 2,
  "adults": 2,
  "children": 0,
  "babies": 0,
  "meal": "BB",
  "market_segment": "Online TA",
  "distribution_channel": "TA/TO",
  "reserved_room_type": "A"
}
```

Tous les champs sont requis ; children peut être null. Les nombres de personnes et de jours sont des entiers non négatifs. Les dates suivent ISO YYYY-MM-DD. Le formatage du prompt doit être identique au fichier hotelai/prepare_data.py ; centraliser les fonctions de sérialisation au sprint 1.

Sortie :
```json
{"is_canceled": 1}
```

0 : réservation honorée selon le label historique. 1 : annulation ou no-show prédit. Pas de pourcentage de confiance non calibré. Si le modèle n'est pas prêt, 503 ; sortie non conforme, réponse d'erreur contrôlée.

## POST /v1/ask

Entrée : `{"question":"Quels sont les délais d'annulation ?" }`

Sortie :
```json
{"answer":"[Réponse fondée sur les extraits retrouvés]","sources":["annulation_flexible.md"]}
```

Les identifiants de sources sont limités aux documents réellement retrouvés. Pas de réponse au-delà du corpus. Si insuffisant : `{"answer":"Je ne trouve pas la réponse dans les documents.","sources":[]}`. Si index non prêt : 503.

## GET /health
```json
{"status":"ok","finetune_loaded":false,"rag_ready":false}
```

Les booléens reflètent véritablement les modules disponibles. L'UI doit montrer une erreur lisible si un module est indisponible.
