"""InternVL3.5-8B P4: LoRA mitigation with a group-disjoint split."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
QWEN = Path(os.environ.get('P4_DATA_ROOT', '<PATH_TO_PREPARED_P4_DATA>'))
BASELINE = Path(os.environ.get('BASELINE_RESULTS_ROOT', '<PATH_TO_BASELINE_RESULTS>'))
ROOT = Path(os.environ.get('P4_OUTPUT_ROOT', './outputs/internvl35_p4'))
MODEL = Path(os.environ.get('BASE_MODEL_PATH', '<PATH_TO_BASE_MODEL>'))
VENDOR = HERE / 'upstream'
REVISION = '9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79'
HOST = os.environ.get('P4_ALLOWED_HOST', '')
SEED = 20260920
ARMS = ['p0_baseline', 'p1_visual_no_prior', 'p2_fewshot3', 'p3_cot', 'p4_lora']
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
    target_modules=r'model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))')

def now():
    return datetime.now(timezone.utc).isoformat()

def read(path):
    return json.loads(Path(path).read_text())

def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    tmp.chmod(0o644)
    tmp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def guard():
    if HOST and socket.gethostname() != HOST:
        raise RuntimeError('The current host does not match P4_ALLOWED_HOST.')

def examples(split):
    assert split in ('train', 'val')
    return [json.loads(s) for s in (QWEN/f'data/{split}.jsonl').read_text().splitlines()]

def evaluator():
    spec = importlib.util.spec_from_file_location('internvl35_p4_frozen_eval', QWEN/'inputs/eval_v2.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def load_model(device=0, adapter=None, train=False):
    guard()
    import torch
    from transformers import AutoTokenizer
    from upstream.modeling_internvl_chat import InternVLChatModel
    from peft import LoraConfig, get_peft_model, PeftModel
    torch.set_num_threads(4)
    model, info = InternVLChatModel.from_pretrained(str(MODEL), dtype=torch.bfloat16,
        low_cpu_mem_usage=True, use_flash_attn=False, local_files_only=True, output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')), info
    assert read(MODEL/'DOWNLOAD_COMPLETE.json')['revision']==REVISION
    model.requires_grad_(False)
    model.eval()
    model.language_model.config._attn_implementation = 'sdpa'
    model.language_model.model.config._attn_implementation = 'sdpa'
    if adapter:
        model.language_model = PeftModel.from_pretrained(model.language_model, str(adapter), is_trainable=train)
    elif train:
        model.language_model = get_peft_model(model.language_model, LoraConfig(task_type='CAUSAL_LM', **LORA))
    model.to(device=torch.device('cuda', device))
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True, use_fast=False, local_files_only=True)
    model.img_context_token_id = tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
    if train:
        model.language_model.train()
        model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.language_model.config.use_cache = False
        names = [n for n,p in model.named_parameters() if p.requires_grad]
        assert len(names) == 504 and all('.model.layers.' in n and 'lora_' in n for n in names), names[:8]
    return model, tokenizer, info

def encode(model, tokenizer, row):
    import torch
    from PIL import Image
    sys.path.insert(0, str(PROJECT/'spatiolm_eval'))
    from preprocessing import load_image
    from upstream.conversation import get_conv_template
    content = row['messages'][0]['content']
    assert [c['type'] for c in content] == ['image', 'text']
    with Image.open(content[0]['image']) as im:
        pixels = load_image(im.convert('RGB'), input_size=448, max_num=6)
    conv = get_conv_template(model.template)
    conv.system_message = model.system_message
    conv.append_message(conv.roles[0], '<image>\n'+content[1]['text'])
    conv.append_message(conv.roles[1], None)
    prefix = conv.get_prompt().replace('<image>', '<img>'+'<IMG_CONTEXT>'*model.num_image_token*len(pixels)+'</img>', 1)
    answer = row['messages'][1]['content'][0]['text']
    full = tokenizer(prefix+answer+conv.sep, return_tensors='pt')
    before = tokenizer(prefix, return_tensors='pt')['input_ids']
    n = before.shape[1]
    assert torch.equal(full['input_ids'][:,:n], before), row['id']
    labels = full['input_ids'].clone()
    labels[:,:n] = -100
    assert tokenizer.decode(labels[labels!=-100], skip_special_tokens=True).strip() == answer
    assert full['input_ids'].shape[1] <= 4096, (row['id'], full['input_ids'].shape)
    assert int((full['input_ids']==model.img_context_token_id).sum()) == len(pixels)*model.num_image_token
    return dict(input_ids=full['input_ids'], attention_mask=full['attention_mask'], labels=labels, pixel_values=pixels)

def loss_module(model):
    import torch
    import torch.nn.functional as F
    class AnswerLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = model

        def forward(self, input_ids, attention_mask, labels, pixel_values, full_logits=False):
            with torch.no_grad():
                vit = self.base.extract_feature(pixel_values)
                embedded = self.base.language_model.get_input_embeddings()(input_ids).clone()
                mask = input_ids == self.base.img_context_token_id
                assert int(mask.sum()) == vit.shape[0]*vit.shape[1]
                embedded[mask] = vit.reshape(-1, embedded.shape[-1])
            positions = torch.where(labels[0,1:]!=-100)[0]
            out = self.base.language_model(inputs_embeds=embedded, attention_mask=attention_mask,
                use_cache=False,
                logits_to_keep=0 if full_logits else positions)
            logits = out.logits[0, positions] if full_logits else out.logits[0]
            loss = F.cross_entropy(logits.float(), labels[0,positions+1])
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite assistant-only loss')
            return loss
    return AnswerLoss()

def to_device(batch, device):
    import torch
    return {k:v.to(device=device, dtype=torch.bfloat16 if k=='pixel_values' else v.dtype) for k,v in batch.items()}

def bind():
    signature = dict(files={p.name:sha(p) for p in HERE.glob('*.py') if p.name in ['core.py','train.py']},
        source_data_manifest=sha(QWEN/'data_manifest.json'),
        data={p.name:sha(p) for p in (QWEN/'data').glob('*')},
        model_config=sha(MODEL/'config.json'), model_index=sha(MODEL/'model.safetensors.index.json'),
        preprocessing=sha(PROJECT/'spatiolm_eval/preprocessing.py'),
        vendor={str(p.relative_to(VENDOR)):sha(p) for p in VENDOR.rglob('*.py')})
    path=ROOT/'runtime_signature.json'
    if path.exists():
        assert read(path)==signature, 'Training code or frozen inputs changed; do not mix runs.'
    else:
        write(path, signature)
    return signature
