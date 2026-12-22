"""Compare majority, base and adapter, counting invalid generations as errors."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from finetuning.data import read_examples, parse_response
from finetuning.predict import Predictor, BASE_MODEL


def metrics(labels, predictions):
    if not labels or len(labels) != len(predictions) or any(type(x) is not int or x not in (0, 1) for x in labels) or any(x is not None and (type(x) is not int or x not in (0, 1)) for x in predictions):
        raise ValueError('Labels ou prédictions invalides')
    matrix = [[sum(y == c and pred == p for y, pred in zip(labels, predictions)) for p in (0, 1, None)] for c in (0, 1)]
    def scores(c):
        tp = matrix[c][c]
        fp = matrix[1-c][c]
        fn = sum(matrix[c]) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return precision, recall, f1
    p, r, f = scores(1)
    invalid = sum(x is None for x in predictions)
    return {'n': len(labels), 'invalid_count': invalid, 'valid_json_rate': (len(labels)-invalid)/len(labels), 'accuracy': (matrix[0][0]+matrix[1][1])/len(labels), 'precision': p, 'recall': r, 'f1': f, 'macro_f1': (scores(0)[2]+f)/2, 'confusion_matrix': matrix, 'confusion_columns': ['0', '1', 'invalid'], 'confusion_rows': ['0', '1']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data/prepared')
    p.add_argument('--adapter', default='outputs/adapter')
    p.add_argument('--output', default='outputs/results.json')
    p.add_argument('--base-model', default=BASE_MODEL)
    p.add_argument('--split', choices=['validation', 'test'], default='test')
    a = p.parse_args()
    train = read_examples(Path(a.data_dir) / 'train.jsonl')
    rows = read_examples(Path(a.data_dir) / (a.split + '.jsonl'))
    def label(row): return parse_response(row['messages'][2]['content'])['is_canceled']
    labels = [label(row) for row in rows]
    counts = Counter(map(label, train))
    majority = max((0, 1), key=lambda c: (counts[c], -c))
    results = {'split': a.split, 'base_model': a.base_model, 'adapter': a.adapter, 'created_utc': datetime.now(timezone.utc).isoformat(), 'majority_class_from_train': majority, 'majority': metrics(labels, [majority] * len(rows))}
    for name, use_adapter in [('base', False), ('lora', True)]:
        predictor = Predictor(adapter_path=a.adapter, base_model=a.base_model, use_adapter=use_adapter)
        predictions = []
        for i, row in enumerate(rows, 1):
            booking = json.loads(row['messages'][1]['content'].removeprefix('Réservation : '))
            raw = predictor.raw(booking)
            try:
                prediction = parse_response(raw)['is_canceled']
            except ValueError:
                prediction = None
            predictions.append(prediction)
            if i % 50 == 0: print(f'{name}: {i}/{len(rows)}', flush=True)
        results[name] = metrics(labels, predictions)
        del predictor
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
