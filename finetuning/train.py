"""Pilot CUDA LoRA training; never reads the test partition."""
import argparse
import json
from pathlib import Path

from finetuning.data import read_examples, tokenize_example, SFTCollator
from finetuning.predict import BASE_MODEL


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', default='data/prepared')
    p.add_argument('--output', default='outputs')
    p.add_argument('--base-model', default=BASE_MODEL)
    p.add_argument('--epochs', type=float, default=1)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--gradient-accumulation', type=int, default=8)
    p.add_argument('--learning-rate', type=float, default=2e-4)
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, TaskType
    if not torch.cuda.is_available():
        raise RuntimeError('GPU CUDA requis pour cet entraînement. Ne pas lancer sur Intel UHD.')
    set_seed(a.seed)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    tokenizer.pad_token = tokenizer.eos_token
    datasets = {s: [tokenize_example(row, tokenizer, a.max_length) for row in read_examples(Path(a.data_dir) / (s + '.jsonl'))] for s in ('train', 'validation')}
    model = AutoModelForCausalLM.from_pretrained(a.base_model, torch_dtype=torch.float16)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=['q_proj', 'v_proj'], bias='none'))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    if not trainable or trainable >= total:
        raise RuntimeError('Paramètres LoRA entraînables inattendus.')
    info = vars(a) | {'trainable_parameters': trainable, 'total_parameters': total, 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'lora': {'r': 8, 'alpha': 16, 'dropout': 0.05, 'targets': ['q_proj', 'v_proj']}}
    (out / 'training_config.json').write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    args = TrainingArguments(output_dir=str(out / 'checkpoints'), num_train_epochs=a.epochs, per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size, gradient_accumulation_steps=a.gradient_accumulation, learning_rate=a.learning_rate, fp16=True, logging_steps=10, eval_strategy='epoch', save_strategy='epoch', save_total_limit=2, report_to='none', seed=a.seed, data_seed=a.seed, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=datasets['train'], eval_dataset=datasets['validation'], data_collator=SFTCollator(tokenizer.pad_token_id))
    result = trainer.train()
    model.save_pretrained(out / 'adapter', safe_serialization=True)
    tokenizer.save_pretrained(out / 'adapter')
    trainer.save_state()
    (out / 'training_log.json').write_text(json.dumps({'metrics': result.metrics, 'history': trainer.state.log_history}, indent=2), encoding='utf-8')
    print(f'Adaptateur enregistré : {out / "adapter"}; paramètres entraînables : {trainable}/{total}')


if __name__ == '__main__':
    main()
