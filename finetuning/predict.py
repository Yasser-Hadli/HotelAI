"""CPU/GPU inference. Load once and reuse a Predictor for multiple bookings."""
import os
from pathlib import Path
from finetuning.data import booking_prompt, parse_response
from hotelai.prepare_data import SYSTEM

BASE_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
DEFAULT_ADAPTER = Path(__file__).resolve().parents[1] / 'models' / 'v2' / 'adapter'


class ModelUnavailableError(RuntimeError):
    pass


class InvalidModelResponseError(RuntimeError):
    pass


class Predictor:
    def __init__(self, adapter_path=None, base_model=BASE_MODEL, device=None, use_adapter=True):
        if use_adapter and (not adapter_path or not (Path(adapter_path) / 'adapter_config.json').is_file() or not any((Path(adapter_path) / f).is_file() for f in ('adapter_model.safetensors', 'adapter_model.bin'))):
            raise ModelUnavailableError(f'Adaptateur LoRA indisponible : {adapter_path}')
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            self.torch = torch
            self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
            self.tokenizer = AutoTokenizer.from_pretrained(base_model)
            self.model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float16 if self.device == 'cuda' else torch.float32)
            if use_adapter:
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(self.model, str(adapter_path))
            self.model.to(self.device).eval()
        except Exception as exc:
            raise ModelUnavailableError(f'Chargement du modèle impossible : {exc}') from exc

    def raw(self, booking):
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': booking_prompt(booking)}]
        encoded = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            output = self.model.generate(encoded, attention_mask=self.torch.ones_like(encoded), max_new_tokens=32, do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0][encoded.shape[-1]:], skip_special_tokens=True)

    def predict(self, booking):
        raw = self.raw(booking)
        try:
            return parse_response(raw)
        except ValueError as exc:
            raise InvalidModelResponseError(str(exc)) from exc


_predictor = None


def predict(booking: dict) -> dict:
    global _predictor
    booking_prompt(booking)
    if _predictor is None:
        _predictor = Predictor(adapter_path=os.environ.get('HOTELAI_ADAPTER', str(DEFAULT_ADAPTER)))
    return _predictor.predict(booking)
