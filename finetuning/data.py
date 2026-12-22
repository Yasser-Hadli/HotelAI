"""Validation, prompt construction and assistant-only supervised tokenization."""
import json
from datetime import date
from pathlib import Path

from hotelai.prepare_data import FIELDS, INTEGER_FIELDS, SYSTEM


def booking_prompt(booking):
    if not isinstance(booking, dict) or set(booking) != set(FIELDS):
        raise ValueError("La réservation doit contenir exactement les 12 champs du contrat.")
    for name in INTEGER_FIELDS:
        value = booking[name]
        if name == "children" and value is None:
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} doit être un entier non négatif.")
    for name in set(FIELDS) - INTEGER_FIELDS:
        if not isinstance(booking[name], str) or not booking[name]:
            raise ValueError(f"{name} doit être une chaîne non vide.")
    try:
        if date.fromisoformat(booking['arrival_date']).isoformat() != booking['arrival_date']:
            raise ValueError()
    except ValueError as exc:
        raise ValueError("arrival_date doit être au format YYYY-MM-DD.") from exc
    return "Réservation : " + json.dumps({k: booking[k] for k in FIELDS}, ensure_ascii=False, separators=(',', ':'))


def parse_response(text):
    def unique(pairs):
        result = {}
        for k, v in pairs:
            if k in result:
                raise ValueError('Clé JSON dupliquée')
            result[k] = v
        return result
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except (ValueError, TypeError) as exc:
        raise ValueError('Réponse JSON invalide') from exc
    if not isinstance(obj, dict) or set(obj) != {'is_canceled'} or type(obj['is_canceled']) is not int or obj['is_canceled'] not in (0, 1):
        raise ValueError('Réponse non conforme au contrat')
    return obj


def read_examples(path):
    rows = []
    with Path(path).open(encoding='utf-8') as f:
        for number, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                messages = row['messages']
                if set(row) != {'messages'} or [m['role'] for m in messages] != ['system', 'user', 'assistant']:
                    raise ValueError('rôles invalides')
                if any(set(m) != {'role', 'content'} for m in messages) or messages[0]['content'] != SYSTEM:
                    raise ValueError('messages invalides')
                prefix = 'Réservation : '
                content = messages[1]['content']
                if not content.startswith(prefix) or booking_prompt(json.loads(content[len(prefix):])) != content:
                    raise ValueError('réservation non canonique')
                parse_response(messages[2]['content'])
                rows.append(row)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'{path}:{number}: {exc}') from exc
    if not rows:
        raise ValueError(f'{path}: fichier vide')
    return rows


def tokenize_example(row, tokenizer, max_length=512):
    messages = row['messages']
    prefix = tokenizer.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if full[:len(prefix)] != prefix:
        raise ValueError('Le préfixe du chat template ne correspond pas à la conversation complète.')
    if len(full) > max_length:
        raise ValueError(f'Exemple trop long ({len(full)} > {max_length}); aucune troncature silencieuse.')
    if len(full) <= len(prefix):
        raise ValueError('Réponse assistant vide après tokenisation.')
    return {'input_ids': full, 'attention_mask': [1] * len(full), 'labels': [-100] * len(prefix) + full[len(prefix):]}


class SFTCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        import torch
        length = max(len(x['input_ids']) for x in examples)
        return {key: torch.tensor([x[key] + [pad] * (length - len(x[key])) for x in examples], dtype=torch.long)
                for key, pad in [('input_ids', self.pad_token_id), ('attention_mask', 0), ('labels', -100)]}
