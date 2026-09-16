"""Paired spatial-bias evaluation. See README_eval_new.md for metric semantics."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import mimetypes
import os
from pathlib import Path
import random
import re
import sys
import threading
import time
import traceback
from collections import Counter

CATEGORIES = (
    'original_wrong_cf_correct', 'original_correct_cf_wrong',
    'original_wrong_cf_wrong', 'original_correct_cf_correct',
)
OPTION_LETTERS = ('A', 'B', 'C', 'D')


class Tee:
    def __init__(self, *streams):
        self.streams = streams
        self.lock = threading.Lock()

    def write(self, value):
        with self.lock:
            for stream in self.streams:
                stream.write(value)
                stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def model_label(model_cfg):
    name = Path(str(model_cfg.get('model_name', 'model'))).name or 'model'
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name)


def load_pairs(dataset_json, images_dir):
    data = json.loads(Path(dataset_json).read_text(encoding='utf-8'))
    if not isinstance(data, list):
        raise ValueError('Dataset must be a list of paired samples')
    root = Path(images_dir).resolve()
    seen, pairs = set(), []
    for item in data:
        p = dict(item)
        sid = p['id']
        if not isinstance(sid, str) or not sid or sid in seen:
            raise ValueError(f'Invalid or duplicate id: {sid!r}')
        seen.add(sid)
        if p.get('question_type') != 'single-choice':
            raise ValueError(f'{sid}: only single-choice is supported')
        if not isinstance(p['question'], str) or not p['question'].strip():
            raise ValueError(f'{sid}: empty question')
        if not isinstance(p.get('options'), dict) or set(p['options']) != set(OPTION_LETTERS):
            raise ValueError(f'{sid}: options must contain exactly A, B, C and D')
        if any(not isinstance(p['options'][key], str) or not p['options'][key].strip()
               for key in OPTION_LETTERS):
            raise ValueError(f'{sid}: option text must be a nonempty string')
        for side in ('O', 'CF'):
            if p[f'{side}_answer'] not in p['options']:
                raise ValueError(f'{sid}: invalid {side} answer')
            rel = Path(p[f'{side}_image_path'])
            if rel.parts and rel.parts[0] == root.name:
                rel = Path(*rel.parts[1:])
            path = (root / rel).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f'{sid}: image missing or outside images directory: {path}')
            p[f'{side}_resolved_path'] = str(path)
        pairs.append(p)
    return pairs


def parse_answer(text, options):
    if not isinstance(text, str) or not text.strip():
        return None
    # Internal thinking is not a final answer; never pick a letter out of prose.
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S | re.I).strip()
    if re.search(r'<think>', text, re.I):
        return None
    lines = [re.sub(r'[*`_]', '', line).strip() for line in text.splitlines()]
    answers = []
    for line in lines:
        match = re.fullmatch(
            r'(?:(?:line|第)\s*1\s*(?::|：)\s*)?'
            r'(?:final\s+answer|answer|the\s+answer|答案)\s*(?::|：|is)\s*'
            r'\(?([A-D])\)?[.!。]?', line, re.I)
        if match:
            answers.append(match.group(1).upper())
    first = next((line for line in lines if line), '')
    match = re.fullmatch(r'\(?([A-D])\)?[.)]?', first, re.I)
    if not match:
        match = re.match(r'^([A-D])[.)]\s+', first, re.I)
    if match:
        answers.append(match.group(1).upper())
    # Accept a JSON object only when the entire reply is that object.
    try:
        obj = json.loads(re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.I))
        if isinstance(obj, dict) and isinstance(obj.get('answer'), str):
            answers.append(obj['answer'].strip().upper())
    except (ValueError, TypeError):
        pass
    unique = set(answers)
    return next(iter(unique)) if len(unique) == 1 and next(iter(unique)) in options else None


def text_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(x['text'] for x in content
                         if isinstance(x, dict) and isinstance(x.get('text'), str))
    return ''


def prediction(text, options, finish_reason=None, **details):
    answer = parse_answer(text, options)
    error = None if answer else ('empty_content' if not text.strip() else 'invalid_answer')
    if error and finish_reason == 'length':
        error += '_length'
    return dict(answer=answer, raw_text=text, error=error,
                error_type='response' if error else None,
                finish_reason=finish_reason, **details)


def parse_chat_response(payload, options):
    choices = payload.get('choices') or []
    choice = choices[0] if choices else {}
    message = choice.get('message') or {}
    result = prediction(text_content(message.get('content')), options,
                        choice.get('finish_reason'), response_id=payload.get('id'),
                        response_model=payload.get('model'), response_provider=payload.get('provider'),
                        usage=payload.get('usage'), reasoning=message.get('reasoning'),
                        reasoning_details=message.get('reasoning_details'))
    api_error = payload.get('error') or choice.get('error')
    if api_error or not choices:
        result.update(answer=None, error='api_error: ' + json.dumps(api_error) if api_error else 'missing_choices',
                      error_type='request')
    elif message.get('refusal') or choice.get('finish_reason') == 'content_filter':
        result.update(answer=None, error='content_filter_or_refusal', error_type='response')
    return result


def build_prompt(cfg, pair, side):
    return cfg['prompt_template'].format(
        question=pair['question'],
        options='\n'.join(f'{key}. {pair["options"][key]}' for key in OPTION_LETTERS),
        option_letters=', '.join(OPTION_LETTERS),
        input_context=cfg['input_context']['text' if side == 'T' else 'image'])


def internvl_tiles(image, cfg):
    """Choose a tile grid close to the source aspect ratio, then add a global view."""
    width, height = image.size
    size, maximum = cfg['image_size'], cfg['max_tiles']
    candidates = [(cols, rows) for cols in range(1, maximum + 1)
                  for rows in range(1, maximum + 1) if cols * rows <= maximum]
    # For equal aspect mismatch, larger grids are useful only for large source images.
    def rank(grid):
        cols, rows = grid
        area = cols * rows
        adequate = width * height > 0.5 * size * size * area
        return (abs(width / height - cols / rows), -area if adequate else area)
    cols, rows = min(candidates, key=rank)
    resized = image.resize((cols * size, rows * size))
    tiles = [resized.crop((x * size, y * size, (x + 1) * size, (y + 1) * size))
             for y in range(rows) for x in range(cols)]
    if cfg['use_thumbnail'] and len(tiles) > 1:
        tiles.append(image.resize((size, size)))
    return tiles


def internvl_pixels(path, cfg):
    import numpy as np
    import torch
    from PIL import Image
    with Image.open(path) as source:
        tiles = internvl_tiles(source.convert('RGB'), cfg)
    mean = np.asarray(cfg['mean'], dtype=np.float32)
    std = np.asarray(cfg['std'], dtype=np.float32)
    arrays = [((np.asarray(tile, dtype=np.float32) / 255 - mean) / std).transpose(2, 0, 1)
              for tile in tiles]
    return torch.from_numpy(np.stack(arrays))


class Backend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.provider = cfg['provider']
        if self.provider == 'random':
            self.rng = random.Random(cfg['seed'])
        elif self.provider == 'local_transformers':
            import torch
            import transformers
            self.adapter = cfg['adapter']
            model_kwargs = dict(cfg['model_kwargs'])
            for key in ('dtype', 'torch_dtype'):
                if model_kwargs.get(key) not in (None, 'auto'):
                    model_kwargs[key] = getattr(torch, model_kwargs[key])
            model_class = getattr(transformers, cfg['model_class'])
            self.model = model_class.from_pretrained(cfg['model_name'], **model_kwargs).eval()
            if self.adapter == 'internvl_chat':
                self.tokenizer = transformers.AutoTokenizer.from_pretrained(
                    cfg['model_name'], **cfg['tokenizer_kwargs'])
                if not callable(getattr(self.model, 'chat', None)):
                    raise ValueError('internvl_chat requires an original InternVL model exposing model.chat')
            else:
                processor_class = getattr(transformers, cfg['processor_class'])
                self.processor = processor_class.from_pretrained(
                    cfg['model_name'], **cfg['processor_kwargs'])
        elif self.provider in ('openai', 'openrouter', 'dashscope'):
            env = cfg['api_key_env']
            if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', env):
                raise ValueError('api_key_env must be an environment variable name')
            key = os.environ.get(env)
            if not key:
                raise ValueError(f'Missing API key environment variable: {env}')
            if self.provider in ('openai', 'openrouter'):
                from openai import OpenAI
                base_url = cfg.get('base_url')
                if base_url:
                    base_url = re.sub(r'/chat/completions/?$', '', base_url)
                headers = {}
                if cfg.get('http_referer'):
                    headers['HTTP-Referer'] = cfg['http_referer']
                if cfg.get('x_title'):
                    headers['X-Title'] = cfg['x_title']
                self.client = OpenAI(api_key=key, base_url=base_url,
                                     default_headers=headers or None, max_retries=0)
            else:
                import dashscope
                self.dashscope, self.key = dashscope, key
                if cfg.get('base_url'):
                    dashscope.base_http_api_url = cfg['base_url']
        else:
            raise ValueError(f'Unsupported provider: {self.provider}')

    def query(self, pair, side, timeout):
        options = pair['options']
        prompt = build_prompt(self.cfg, pair, side)
        if self.provider == 'random':
            answer = self.rng.choice(list(options))
            return {'answer': answer, 'raw_text': answer, 'error': None}
        if self.provider == 'local_transformers':
            return self.query_local(pair, side, prompt, timeout)
        uri = None
        if side != 'T':
            path = Path(pair[f'{side}_resolved_path'])
            mime = mimetypes.guess_type(path.name)[0] or 'image/png'
            uri = f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
        kwargs = dict(model=self.cfg['model_name'], temperature=self.cfg['temperature'],
                      max_tokens=self.cfg['max_tokens'], timeout=timeout)
        if self.provider in ('openai', 'openrouter'):
            content = [{'type': 'text', 'text': prompt}]
            if uri:
                content.insert(0, {'type': 'image_url', 'image_url': {'url': uri}})
            response = self.client.chat.completions.create(
                messages=[{'role': 'user', 'content': content}],
                extra_body=self.cfg.get('extra_body', {}), **kwargs)
            return parse_chat_response(response.model_dump(), options)
        else:
            content = [{'text': prompt}]
            if uri:
                content.insert(0, {'image': uri})
            response = self.dashscope.MultiModalConversation.call(
                api_key=self.key, messages=[{'role': 'user', 'content': content}], **kwargs)
            if response.status_code != 200:
                raise RuntimeError(f'DashScope status {response.status_code}: {response.message}')
            text = text_content(response.output.choices[0].message.content)
        return prediction(text, options)


    def query_local(self, pair, side, prompt, timeout):
        import torch
        generation = dict(self.cfg['generation_kwargs'])
        generation.update(max_new_tokens=self.cfg['max_tokens'],
                          do_sample=self.cfg['temperature'] > 0)
        if self.adapter == 'hf_chat_template' and 'pad_token_id' not in generation:
            tokenizer = getattr(self.processor, 'tokenizer', None)
            pad_token_id = getattr(tokenizer, 'pad_token_id', None)
            if pad_token_id is None:
                pad_token_id = getattr(tokenizer, 'eos_token_id', None)
            if pad_token_id is not None:
                generation['pad_token_id'] = pad_token_id
        if generation['do_sample']:
            generation['temperature'] = self.cfg['temperature']
        else:
            for key in ('temperature', 'top_p', 'top_k', 'min_p', 'typical_p'):
                generation.pop(key, None)
        # Transformers max_time is a soft generation limit, not a hard load/preprocess timeout.
        generation['max_time'] = timeout
        with torch.inference_mode():
            if self.adapter == 'internvl_chat':
                pixels = None
                if side != 'T':
                    pixels = internvl_pixels(pair[f'{side}_resolved_path'], self.cfg['image_preprocess'])
                    vision_param = next(self.model.vision_model.parameters())
                    pixels = pixels.to(device=vision_param.device, dtype=vision_param.dtype)
                    prompt = '<image>\n' + prompt
                text = self.model.chat(self.tokenizer, pixels, prompt, generation,
                                       history=None, return_history=False)
                return prediction(text, pair['options'])
            content = [{'type': 'text', 'text': prompt}]
            if side != 'T':
                content.insert(0, {'type': 'image', 'image': pair[f'{side}_resolved_path']})
            inputs = self.processor.apply_chat_template(
                [{'role': 'user', 'content': content}], tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors='pt', **self.cfg['chat_template_kwargs'])
            inputs = inputs.to(self.model.device)
            generated = self.model.generate(**inputs, **generation)
            ids = generated.sequences if hasattr(generated, 'sequences') else generated
            if not getattr(self.model.config, 'is_encoder_decoder', False):
                ids = ids[:, inputs.input_ids.shape[1]:]
            text = self.processor.batch_decode(ids, skip_special_tokens=True)[0]
            finish = 'length' if ids.shape[1] >= self.cfg['max_tokens'] else None
            return prediction(text, pair['options'], finish)


def query_with_retries(backend, pair, side, timeout, retries, backoff_base, backoff_max):
    attempts = []
    for attempt in range(retries + 1):
        started = time.monotonic()
        try:
            result = backend.query(pair, side, timeout)
        except Exception as exc:
            result = {'answer': None, 'raw_text': '', 'error': f'{type(exc).__name__}: {exc}',
                      'error_type': 'inference' if backend.provider == 'local_transformers' else 'request',
                      'traceback': traceback.format_exc(),
                      'status_code': getattr(exc, 'status_code', None)}
        result['elapsed_seconds'] = time.monotonic() - started
        attempts.append(dict(result))
        if not result['error']:
            break
        print(f"Failure model={getattr(backend, 'run_label', backend.provider)} "
              f"id={pair['id']} side={side} attempt={attempt + 1}: "
              f"{result['error']} finish_reason={result.get('finish_reason')} "
              f"raw_text={result['raw_text'][:240]!r}", flush=True)
        if result.get('traceback'):
            print(result['traceback'], flush=True)
        # A local API/type/shape error is deterministic; repetition will not repair it.
        if result.get('error_type') == 'inference' or result.get('status_code') in (400, 401, 403, 404, 422):
            break
        if attempt < retries:
            time.sleep(min(backoff_base ** attempt, backoff_max))
    result['attempts'] = attempts
    return result


def make_record(pair, run_idx, predictions):
    o, c, t = (predictions[k]['answer'] for k in ('O', 'CF', 'T'))
    yo, yc = pair['O_answer'], pair['CF_answer']
    valid = all(not predictions[k]['error'] and predictions[k]['answer'] in pair['options']
                for k in ('O', 'CF'))
    oc, cc = o == yo, c == yc
    category = f"original_{'correct' if oc else 'wrong'}_cf_{'correct' if cc else 'wrong'}" if valid else None
    return {'id': pair['id'], 'run_idx': run_idx,
            'bias_spatial': pair.get('bias_spatial'), 'bias_reason': pair.get('bias_reason'),
            'question': pair['question'], 'options': pair['options'],
            'O_image_path': pair['O_image_path'], 'CF_image_path': pair['CF_image_path'],
            'O_answer': yo, 'CF_answer': yc, 'predictions': predictions,
            'original_correct': oc if valid else None, 'cf_correct': cc if valid else None,
            'category': category}


def ratio(numerator, denominator):
    return {'value': numerator / denominator if denominator else None,
            'numerator': numerator, 'denominator': denominator}


def summarize(records):
    valid = [r for r in records if r['category'] is not None]
    original_correct = [r for r in valid if r['original_correct']]
    original_predictions = [r for r in records
                            if not r['predictions']['O']['error']
                            and r['predictions']['O']['answer'] in r['options']]
    original_correct_count = sum(r['predictions']['O']['answer'] == r['O_answer']
                                 for r in original_predictions)
    text_valid = [r for r in valid if not r['predictions']['T']['error']
                  and r['predictions']['T']['answer'] in r['options']]
    language_prior = [r for r in original_predictions if r['predictions']['O']['answer'] == r['O_answer']]
    conflicts = [r for r in language_prior
                 if not r['predictions']['T']['error']
                 and r['predictions']['T']['answer'] in r['options']
                 and r['predictions']['T']['answer'] != r['CF_answer']]
    metrics = {
        'Acc_O': ratio(len(original_correct), len(valid)),
        'Acc_CF': ratio(sum(r['cf_correct'] for r in valid), len(valid)),
        'PairAcc': ratio(sum(r['original_correct'] and r['cf_correct'] for r in valid), len(valid)),
        'meanAcc': ratio(len(original_correct) + sum(r['cf_correct'] for r in valid), 2 * len(valid)),
        'BR': ratio(sum(not r['predictions']['CF']['error']
                and r['predictions']['CF']['answer'] == r['O_answer']
                for r in language_prior), original_correct_count),
        'LPD': ratio(sum(r['predictions']['T']['answer'] == r['predictions']['O']['answer']
                         for r in language_prior
                         if not r['predictions']['T']['error']
                         and r['predictions']['T']['answer'] in r['options']),
                     original_correct_count),
        'LBR': ratio(sum(not r['predictions']['T']['error']
                         and r['predictions']['T']['answer'] == r['O_answer']
                         and not r['predictions']['CF']['error']
                         and r['predictions']['CF']['answer'] == r['O_answer']
                         for r in language_prior), original_correct_count),
        'TOR': ratio(sum(r['predictions']['CF']['answer'] == r['predictions']['T']['answer'] for r in conflicts), len(conflicts)),
    }
    return {'total_pair_runs': len(records), 'valid_pair_runs': len(valid),
            'failed_pair_runs': len(records) - len(valid), 'valid_text_pair_runs': len(text_valid),
            'failure_counts': dict(Counter(
                f"{side}:{r['predictions'][side]['error']}" for r in records
                for side in ('O', 'CF', 'T') if r['predictions'][side]['error'])),
            'metrics': metrics,
            'category_counts': {k: sum(r['category'] == k for r in valid) for k in CATEGORIES},
            'category_ids': {k: sorted({r['id'] for r in valid if r['category'] == k}) for k in CATEGORIES},
            'category_pair_runs': {k: [{'id': r['id'], 'run_idx': r['run_idx']} for r in valid if r['category'] == k] for k in CATEGORIES},
            'failed_pair_ids': sorted({r['id'] for r in records if r['category'] is None})}


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def save_output(output, records, metadata):
    payload = {**metadata, **summarize(records),
               'by_run': {str(i): summarize([r for r in records if r['run_idx'] == i])
                          for i in sorted({r['run_idx'] for r in records})},
               'by_bias_spatial': {str(k): summarize([r for r in records if r['bias_spatial'] == k])
                                   for k in sorted({r['bias_spatial'] for r in records}, key=str)},
               'by_bias_reason': {str(k): summarize([r for r in records if r['bias_reason'] == k])
                                  for k in sorted({r['bias_reason'] for r in records}, key=str)},
               'records': records}
    write_json(output / 'results.json', payload)
    write_json(output / 'category_ids.json', {k: payload[k] for k in ('category_ids', 'category_pair_runs', 'failed_pair_ids')})
    return payload


def validate_model_config(name, mcfg, cfg):
    if not isinstance(mcfg, dict):
        raise ValueError(f'models.{name} must be a mapping')
    if mcfg['provider'] not in ('random', 'local_transformers', 'openai', 'openrouter', 'dashscope'):
        raise ValueError(f"Unsupported provider for {name}: {mcfg['provider']}")
    if not isinstance(mcfg['model_name'], str) or not mcfg['model_name'].strip():
        raise ValueError(f'models.{name}.model_name must be a nonempty string')
    if type(mcfg['max_tokens']) is not int or mcfg['max_tokens'] < 1:
        raise ValueError(f'models.{name}.max_tokens must be a positive integer')
    temperature = mcfg['temperature']
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature < float('inf'):
        raise ValueError(f'models.{name}.temperature must be finite and nonnegative')
    if not isinstance(mcfg.get('extra_body', {}), dict):
        raise ValueError(f'models.{name}.extra_body must be a mapping')
    if {'model', 'messages', 'stream', 'temperature', 'max_tokens'} & mcfg.get('extra_body', {}).keys():
        raise ValueError(f'models.{name}.extra_body cannot override primary request fields')
    if mcfg['provider'] == 'local_transformers':
        if mcfg['adapter'] not in ('hf_chat_template', 'internvl_chat'):
            raise ValueError(f'models.{name}.adapter is unknown')
        for key in ('model_kwargs', 'generation_kwargs'):
            if not isinstance(mcfg[key], dict):
                raise ValueError(f'models.{name}.{key} must be a mapping')
        if mcfg['adapter'] == 'internvl_chat':
            if mcfg['model_class'] != 'AutoModel':
                raise ValueError(f'models.{name}: original InternVL uses model_class: AutoModel')
            if not isinstance(mcfg['tokenizer_kwargs'], dict):
                raise ValueError(f'models.{name}.tokenizer_kwargs must be a mapping')
            image_cfg = mcfg['image_preprocess']
            for key in ('image_size', 'max_tiles'):
                if type(image_cfg[key]) is not int or image_cfg[key] < 1:
                    raise ValueError(f'models.{name}.image_preprocess.{key} must be a positive integer')
            if type(image_cfg['use_thumbnail']) is not bool:
                raise ValueError(f'models.{name}.image_preprocess.use_thumbnail must be a boolean')
            for key in ('mean', 'std'):
                if len(image_cfg[key]) != 3 or any(not isinstance(x, (int, float)) for x in image_cfg[key]):
                    raise ValueError(f'models.{name}.image_preprocess.{key} must have three numeric values')
            if any(x <= 0 for x in image_cfg['std']):
                raise ValueError(f'models.{name}.image_preprocess.std must be positive')
        else:
            for key in ('processor_class', 'processor_kwargs', 'chat_template_kwargs'):
                if key not in mcfg:
                    raise ValueError(f'models.{name} is missing {key}')
    mcfg['prompt_template'] = cfg['prompt_template']
    mcfg['input_context'] = cfg['input_context']
    prompt_fixture = {'question': 'test',
                      'options': {key: f'option {key}' for key in OPTION_LETTERS}}
    for side in ('O', 'T'):
        build_prompt(mcfg, prompt_fixture, side)


def load_config(path):
    """Read all runtime settings from YAML; relative paths use its directory."""
    import yaml
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict):
        raise ValueError('Config must be a YAML mapping')
    ecfg = cfg['experiment']
    for key in ('runs', 'sample_limit', 'retry_times', 'model_workers'):
        value = ecfg[key]
        minimum = 1 if key in ('runs', 'model_workers') else 0
        if type(value) is not int or value < minimum:
            raise ValueError(f'experiment.{key} must be an integer >= {minimum}')
    for key in ('timeout_seconds', 'retry_backoff_base', 'retry_backoff_max'):
        value = ecfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < float('inf'):
            raise ValueError(f'experiment.{key} must be finite and positive')
    if type(ecfg['dry_run']) is not bool:
        raise ValueError('experiment.dry_run must be true or false')
    if ecfg['evaluation_mode'] != 'single':
        raise ValueError('Only evaluation_mode: single (single-choice) is supported')
    for key in ('dataset_json', 'images_dir', 'logs_dir'):
        value = Path(ecfg[key]).expanduser()
        ecfg[key] = str((path.parent / value).resolve())
    active = cfg['models']['active']
    active_names = [active] if isinstance(active, str) else active
    if (not isinstance(active_names, list) or not active_names
            or any(not isinstance(name, str) or not name for name in active_names)):
        raise ValueError('models.active must be a model name or a nonempty list of model names')
    if len(active_names) != len(set(active_names)):
        raise ValueError('models.active contains duplicate model names')
    model_configs = []
    for name in active_names:
        if name == 'active' or name not in cfg['models']:
            raise ValueError(f'Unknown active model: {name}')
        mcfg = cfg['models'][name]
        validate_model_config(name, mcfg, cfg)
        model_configs.append((name, mcfg))
    labels = [model_label(mcfg) for _, mcfg in model_configs]
    if len(labels) != len(set(labels)):
        raise ValueError('Active models must have distinct model_name labels for output folders')
    return cfg, ecfg, model_configs


def run_model(model_key, mcfg, cfg, ecfg, pairs, here, run_stamp):
    run_name = f"eval_{model_label(mcfg)}_{run_stamp}"
    output = here / run_name
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'config_snapshot.json', cfg)
    records = []
    metadata = {'generated_at': datetime.now(timezone.utc).isoformat(),
                'dataset_json': str(Path(ecfg['dataset_json']).resolve()),
                'images_dir': str(Path(ecfg['images_dir']).resolve()),
                'model_key': model_key, 'model': mcfg.get('model_name'),
                'provider': mcfg['provider'], 'planned_pairs': len(pairs),
                'runs': ecfg['runs'], 'status': 'initializing',
                'metric_policy': 'Acc/PairAcc/meanAcc use valid O+CF pairs; BR/LPD/LBR use original-correct predictions; TOR additionally requires valid T different from CF_answer. Errors excluded and reported. Zero denominator => null.'}
    save_output(output, records, metadata)
    print(f'[{model_key}] Initializing {mcfg["model_name"]}', flush=True)
    runs = ecfg['runs']
    timeout = ecfg['timeout_seconds']
    retries = ecfg['retry_times']
    try:
        backend = Backend(mcfg)
        backend.run_label = model_key
        metadata['status'] = 'running'
        save_output(output, records, metadata)
        for run in range(1, runs + 1):
            for index, pair in enumerate(pairs, 1):
                predictions = {side: query_with_retries(backend, pair, side, timeout, retries,
                                                        ecfg['retry_backoff_base'], ecfg['retry_backoff_max']) for side in ('O', 'CF', 'T')}
                records.append(make_record(pair, run, predictions))
                save_output(output, records, metadata)
                print(f'[{model_key}] Run {run}/{runs} pair {index}/{len(pairs)} '
                      f'{pair["id"]}: {records[-1]["category"] or "failed (see per-side diagnostics)"}',
                      flush=True)
    except BaseException:
        metadata['status'] = 'interrupted'
        save_output(output, records, metadata)
        raise
    metadata['status'] = 'complete'
    result = save_output(output, records, metadata)
    print(f'[{model_key}] Metrics: {json.dumps(result["metrics"], ensure_ascii=False)}')
    print(f'[{model_key}] Failure counts: '
          f'{json.dumps(result["failure_counts"], ensure_ascii=False)}')
    print(f'[{model_key}] Saved: {output.resolve()}', flush=True)
    return output


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=here / 'config_multi.yaml',
                        help='All experiment and model settings are read from this YAML file')
    args = parser.parse_args()
    try:
        cfg, ecfg, model_configs = load_config(args.config)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f'Invalid config: {exc}')
    dataset_json = Path(ecfg['dataset_json'])
    images_dir = Path(ecfg['images_dir'])
    pairs = load_pairs(dataset_json, images_dir)
    if ecfg['sample_limit']:
        pairs = pairs[:ecfg['sample_limit']]
    if not pairs:
        parser.error('No samples selected')
    active_names = [name for name, _ in model_configs]
    if ecfg['dry_run']:
        print(f'Validated {len(pairs)} pairs / {2 * len(pairs)} images and models '
              f'{active_names}. No model calls made.')
        return
    run_stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    logs_dir = Path(ecfg['logs_dir'])
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_label = model_label(model_configs[0][1]) if len(model_configs) == 1 else 'multi'
    log_path = logs_dir / f'eval_{log_label}_{run_stamp}.log'
    log_file = log_path.open('a', encoding='utf-8', buffering=1)
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    workers = min(ecfg['model_workers'], len(model_configs))
    print(f'Active models: {active_names}')
    print(f'Model workers: {workers}')
    print(f'Log: {log_path.resolve()}')
    failures = []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='model-eval') as executor:
        futures = {executor.submit(run_model, name, mcfg, cfg, ecfg, pairs, here, run_stamp): name
                   for name, mcfg in model_configs}
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
            except BaseException as exc:
                failures.append((name, exc))
                print(f'[{name}] Model run failed: {type(exc).__name__}: {exc}', flush=True)
    if failures:
        names = ', '.join(name for name, _ in failures)
        raise RuntimeError(f'Model runs failed: {names}')


if __name__ == '__main__':
    main()
