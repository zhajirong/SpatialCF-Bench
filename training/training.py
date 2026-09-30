"""Single-GPU BF16 LoRA SFT; assistant-only loss and validation-only selection."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import time
from common import config, root, examples, write, read, now, cuda_guard, bind_runtime, environment, model_fingerprint, lock


class SFTCollator:
    def __init__(self, processor, max_length):
        self.processor, self.max_length = processor, max_length

    def __call__(self, rows):
        import torch
        if len(rows) != 1:
            raise ValueError('This collator deliberately requires batch_size=1; use gradient accumulation.')
        messages = rows[0]['messages']
        full = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                    return_dict=True, return_tensors='pt')
        prefix = self.processor.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors='pt')
        n = prefix.input_ids.shape[1]
        if not torch.equal(full.input_ids[:, :n], prefix.input_ids):
            raise RuntimeError(f'Chat prefix does not align for {rows[0]["id"]}; refusing an incorrect loss mask.')
        if full.input_ids.shape[1] > self.max_length:
            raise RuntimeError(f'Over-length input {rows[0]["id"]}: {full.input_ids.shape[1]}; never silently truncate images/labels.')
        labels = full.input_ids.clone()
        labels[:, :n] = -100
        if not (labels != -100).any():
            raise RuntimeError('All labels were masked.')
        expected = messages[-1]['content'][0]['text']
        decoded = self.processor.tokenizer.decode(labels[labels != -100], skip_special_tokens=True).strip()
        if decoded != expected:
            raise RuntimeError(f'Unexpected supervised text: {decoded!r} != {expected!r}')
        full['labels'] = labels
        return full


def training_processor():
    from transformers import AutoProcessor
    cfg = config()
    processor = AutoProcessor.from_pretrained(cfg['model_path'], local_files_only=True)
    # Only train/validation-loss images use this cap; evaluation reloads unchanged base processor.
    processor.image_processor.size = {'shortest_edge': cfg['train']['min_pixels'],
                                      'longest_edge': cfg['train']['max_pixels']}
    return processor


def attach_lora(base):
    from peft import LoraConfig, get_peft_model
    for p in base.parameters():
        p.requires_grad_(False)
    wrapped = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', **config()['lora']))
    trainable = [name for name, p in wrapped.named_parameters() if p.requires_grad]
    if not trainable or any('.language_model.layers.' not in n or 'lora_' not in n for n in trainable):
        raise RuntimeError(f'Unexpected trainable parameters: {trainable[:10]}')
    return wrapped


def assistant_loss(model, inputs):
    """Exact masked next-token CE; project only supervised positions to the large vocabulary."""
    import torch
    import torch.nn.functional as F
    inputs = dict(inputs)
    labels = inputs.pop('labels')
    if labels.shape[0] != 1:
        raise ValueError('Batch size must be one.')
    positions = torch.where(labels[0, 1:] != -100)[0]
    if not positions.numel():
        raise RuntimeError('No supervised next-token positions.')
    outputs = model(**inputs, logits_to_keep=positions, use_cache=False)
    targets = labels[0, positions + 1]
    loss = F.cross_entropy(outputs.logits[0].float(), targets)
    if not torch.isfinite(loss):
        raise FloatingPointError(f'Nonfinite loss: {loss.item()}')
    return loss, outputs


def answer_trainer_class():
    from transformers import Trainer

    class AnswerTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # Custom mean loss must be divided by accumulation steps by Trainer.
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss, outputs = assistant_loss(model, inputs)
            return (loss, outputs) if return_outputs else loss

    return AnswerTrainer


def complete_checkpoints(output):
    return sorted([p for p in output.glob('checkpoint-*') if (p / 'P4_CHECKPOINT_COMPLETE.json').exists()
                   and all((p / name).exists() for name in ['trainer_state.json', 'optimizer.pt', 'scheduler.pt',
                                                         'rng_state.pth', 'adapter_model.safetensors'])],
                  key=lambda p: int(p.name.split('-')[-1]))


def train(smoke=False):
    cuda_guard()
    from pipeline import readiness
    gate = readiness()
    if not gate['ready']:
        raise RuntimeError(f'P2/P3 gate not satisfied: {gate}')
    bind_runtime()
    import torch
    from transformers import Qwen3VLForConditionalGeneration, Trainer, TrainingArguments, TrainerCallback, set_seed
    cfg, settings = config(), config()['train']
    output = root() / ('smoke_training' if smoke else 'training')
    output.mkdir(exist_ok=True)
    complete = output / 'COMPLETE.json'
    if complete.exists():
        print(f'Already completed: {output}', flush=True)
        return
    set_seed(cfg['seed'])
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Expected one BF16-capable selected GPU.')
    write(output / 'environment.json', {**environment(), 'model': model_fingerprint(),
          'gpu': torch.cuda.get_device_name(0), 'free_mib': torch.cuda.mem_get_info()[0] // 2**20})
    processor = training_processor()
    base = Qwen3VLForConditionalGeneration.from_pretrained(cfg['model_path'], local_files_only=True,
              dtype=torch.bfloat16, attn_implementation='sdpa', device_map={'': 0})
    base.config.text_config.use_cache = False
    model = attach_lora(base)
    train_rows, val_rows = examples('train'), examples('val')
    if smoke:
        train_rows, val_rows = train_rows[:4], val_rows[:2]
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    write(output / 'trainable_parameters.json', {'parameters': trainable, 'total': sum(trainable.values()),
          'frozen_vision': all(not p.requires_grad for p in base.model.visual.parameters())})

    class AuditCallback(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            nonzero = 0
            for name, p in model.named_parameters():
                if p.grad is not None:
                    if not p.requires_grad or 'lora_' not in name:
                        raise RuntimeError(f'Frozen parameter acquired a gradient: {name}')
                    if not torch.isfinite(p.grad).all():
                        raise FloatingPointError(f'Nonfinite gradient: {name}')
                    nonzero += int(bool(torch.count_nonzero(p.grad)))
            if nonzero == 0:
                raise RuntimeError('No nonzero adapter gradients; refuse to report successful training.')
            if state.global_step == 0:
                write(output / 'gradient_check.json', {'passed': True, 'nonzero_parameter_tensors': nonzero})

        def on_step_end(self, args, state, control, **kwargs):
            write(output / 'progress.json', {'updated_at': now(), 'global_step': state.global_step,
                'max_steps': state.max_steps, 'epoch': state.epoch, 'best_metric': state.best_metric})
            if not smoke and state.global_step % settings['checkpoint_every_steps'] == 0:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            write(output / f'checkpoint-{state.global_step}' / 'P4_CHECKPOINT_COMPLETE.json',
                  {'step': state.global_step, 'time': now()})

        def on_log(self, args, state, control, logs=None, **kwargs):
            with (output / 'metrics.jsonl').open('a') as f:
                import json
                f.write(json.dumps({'time': now(), 'step': state.global_step, **(logs or {})}) + '\n')

    args = TrainingArguments(output_dir=str(output), num_train_epochs=settings['epochs'],
        max_steps=2 if smoke else -1, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=1 if smoke else settings['gradient_accumulation_steps'],
        learning_rate=settings['learning_rate'], weight_decay=settings['weight_decay'],
        warmup_ratio=settings['warmup_ratio'], max_grad_norm=settings['max_grad_norm'],
        lr_scheduler_type='cosine', optim='adamw_torch', bf16=True,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': False},
        eval_strategy='epoch', save_strategy='epoch', save_total_limit=3,
        load_best_model_at_end=True, metric_for_best_model='eval_loss', greater_is_better=False,
        prediction_loss_only=True, remove_unused_columns=False, label_names=['labels'],
        dataloader_num_workers=0, dataloader_pin_memory=True,
        seed=cfg['seed'], data_seed=cfg['seed'], report_to=[], logging_steps=1 if smoke else 5,
        logging_first_step=True, disable_tqdm=True, save_safetensors=True)
    trainer = answer_trainer_class()(model=model, args=args, train_dataset=train_rows, eval_dataset=val_rows,
        data_collator=SFTCollator(processor, settings['max_sequence_length']), callbacks=[AuditCallback()])
    checkpoints = complete_checkpoints(output)
    result = trainer.train(resume_from_checkpoint=str(checkpoints[-1]) if checkpoints else None)
    if not trainer.state.best_model_checkpoint or not math.isfinite(trainer.state.best_metric):
        raise RuntimeError('No finite validation-selected checkpoint.')
    best = output / 'best_adapter'
    trainer.save_model(str(best))
    trainer.save_state()
    # Save capped processor for reproducible training only; inference MUST load base processor.
    processor.save_pretrained(str(output / 'training_processor'))
    write(complete, {'completed_at': now(), 'smoke': smoke, 'steps': trainer.state.global_step,
        'best_checkpoint': trainer.state.best_model_checkpoint, 'selection': 'minimum validation assistant-token cross entropy',
        'best_val_loss': trainer.state.best_metric, 'adapter': str(best), 'train_metrics': result.metrics,
        'train_examples': len(train_rows), 'val_examples': len(val_rows), 'test_examples_used': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    import os
    cuda_guard()
    with lock(root() / '.training.lock'), lock(root() / f'.gpu_{os.environ["CUDA_VISIBLE_DEVICES"]}.lock'):
        train(smoke=args.smoke)
