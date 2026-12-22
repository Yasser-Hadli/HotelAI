import json
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from finetuning.data import booking_prompt, parse_response, read_examples, tokenize_example, SFTCollator
from finetuning.evaluate import metrics
from finetuning.predict import Predictor, ModelUnavailableError, InvalidModelResponseError

ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return [1, 2, 3] if add_generation_prompt else [1, 2, 3, 4, 5]


class FineTuningTests(unittest.TestCase):
    def test_prepared_files_and_distribution(self):
        manifest = json.loads((ROOT / 'data/prepared/manifest.json').read_text(encoding='utf-8'))
        for name in ('train', 'validation', 'test'):
            rows = read_examples(ROOT / 'data/prepared' / (name + '.jsonl'))
            counts = {str(i): sum(parse_response(r['messages'][2]['content'])['is_canceled'] == i for r in rows) for i in (0, 1)}
            self.assertEqual(counts, manifest['partitions'][name]['label_counts'])

    def test_mask_and_collator(self):
        row = read_examples(ROOT / 'data/prepared/train.jsonl')[0]
        example = tokenize_example(row, FakeTokenizer())
        self.assertEqual(example['labels'], [-100, -100, -100, 4, 5])
        with self.assertRaises(ValueError): tokenize_example(row, FakeTokenizer(), 4)
        try:
            import torch
        except ImportError:
            self.skipTest('torch absent')
        batch = SFTCollator(0)([example, {'input_ids': [1], 'attention_mask': [1], 'labels': [1]}])
        self.assertEqual(batch['labels'][1].tolist(), [1, -100, -100, -100, -100])

    def test_strict_json(self):
        self.assertEqual(parse_response(' {"is_canceled": 1} '), {'is_canceled': 1})
        for value in ('{"is_canceled": true}', '{"is_canceled": 1, "x": 0}', '{"is_canceled": 1, "is_canceled": 0}', 'text {"is_canceled":0}', '{"is_canceled": 1.0}'):
            with self.subTest(value=value), self.assertRaises(ValueError): parse_response(value)

    def test_inference_and_load_error(self):
        with self.assertRaises(ModelUnavailableError): Predictor('missing_adapter')
        predictor = Predictor.__new__(Predictor)
        with patch.object(predictor, 'raw', return_value='{"is_canceled": 0}'):
            self.assertEqual(predictor.predict({}), {'is_canceled': 0})
        with patch.object(predictor, 'raw', return_value='not json'):
            with self.assertRaises(InvalidModelResponseError): predictor.predict({})

    def test_metrics_invalid_predictions_count(self):
        result = metrics([0, 0, 1, 1], [0, None, 1, 0])
        self.assertEqual(result['confusion_matrix'], [[1, 0, 1], [1, 1, 0]])
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['valid_json_rate'], .75)
        self.assertAlmostEqual(result['macro_f1'], (0.5 + 2/3)/2)

    def test_input_validation(self):
        row = read_examples(ROOT / 'data/prepared/train.jsonl')[0]
        text = row['messages'][1]['content']
        booking = json.loads(text.removeprefix('Réservation : '))
        self.assertEqual(booking_prompt(booking), text)
        booking['adults'] = True
        with self.assertRaises(ValueError): booking_prompt(booking)

    def test_raw_passes_attention_mask(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch absent')
        row = read_examples(ROOT / 'data/prepared/train.jsonl')[0]
        booking = json.loads(row['messages'][1]['content'].split(': ', 1)[1])
        predictor = Predictor.__new__(Predictor)
        predictor.torch, predictor.device = torch, 'cpu'
        predictor.tokenizer = MagicMock()
        predictor.tokenizer.apply_chat_template.return_value = torch.tensor([[10, 11]])
        predictor.tokenizer.eos_token_id = 2
        predictor.tokenizer.decode.return_value = '{"is_canceled": 0}'
        predictor.model = MagicMock()
        predictor.model.generate.return_value = torch.tensor([[10, 11, 12]])
        self.assertEqual(predictor.predict(booking), {'is_canceled': 0})
        self.assertEqual(predictor.model.generate.call_args.kwargs['attention_mask'].tolist(), [[1, 1]])

    def test_default_predict_uses_v2_and_does_not_fallback(self):
        import finetuning.predict as module
        row = read_examples(ROOT / 'data/prepared/train.jsonl')[0]
        booking = json.loads(row['messages'][1]['content'].split(': ', 1)[1])
        with patch.object(module, '_predictor', None), patch.dict('os.environ', {}, clear=True), patch.object(module, 'Predictor', side_effect=ModelUnavailableError('indisponible')) as load:
            with self.assertRaises(ModelUnavailableError):
                module.predict(booking)
            self.assertEqual(load.call_count, 1)
            self.assertEqual(Path(load.call_args.kwargs['adapter_path']), ROOT / 'models/v2/adapter')

    def test_imported_results_are_consistent(self):
        for filename in ('validation_results.json', 'final_test_results.json'):
            saved = json.loads((ROOT / 'artifacts/v2' / filename).read_text(encoding='utf8'))
            for name in ('majority', 'base', 'lora'):
                result = saved[name]
                labels, preds = [], []
                for actual, row in enumerate(result['confusion_matrix']):
                    for pred, count in zip((0, 1, None), row):
                        labels.extend([actual] * count)
                        preds.extend([pred] * count)
                computed = metrics(labels, preds)
                for key in ('accuracy', 'precision', 'recall', 'f1', 'macro_f1', 'valid_json_rate'):
                    self.assertAlmostEqual(computed[key], result[key])
