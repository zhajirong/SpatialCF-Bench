"""Paired spatial-bias evaluation. See README_eval_new.md for metric semantics."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import mimetypes
import os
from pathlib import Path
import random
import re
import sys
import time

CATEGORIES = (
    'original_wrong_cf_correct', 'original_correct_cf_wrong',
    'original_wrong_cf_wrong', 'original_correct_cf_correct',
)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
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
        if not p['options'] or any(not re.fullmatch('[A-Z]', k) for k in p['options']):
            raise ValueError(f'{sid}: options must use single uppercase letter keys')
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
    text = text.strip()
    if not text:
        return None
    first_line = text.splitlines()[0].strip()
    if re.fullmatch(r'[A-Z]', first_line, re.IGNORECASE):
        answer = first_line.upper()
        return answer if answer in options else None
    patterns = (
        r'^(?:answer\s*(?::|is)?\s*)?([A-Z])(?=\s|[.)]|$)',
        r'^the\s+answer\s+is\s*[:\-]?\s*([A-Z])(?=\s|[.)]|$)',
    )
    for pattern in patterns:
        match = re.match(pattern, text, re.IGNORECASE)
        if match:
            answer = match.group(1).upper()
            return answer if answer in options else None
    return None


class Backend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.provider = cfg['provider']
        if self.provider == 'random':
            self.rng = random.Random(cfg.get('seed', 42))
        elif self.provider == 'local_transformers':
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            self.processor = AutoProcessor.from_pretrained(cfg['model_name'])
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                cfg['model_name'], dtype='auto', device_map=cfg.get('device_map', 'auto'))
        elif self.provider in ('openai', 'openrouter', 'dashscope'):
            env = cfg.get('api_key_env', 'OPENAI_API_KEY')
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
        prompt = ('Question: ' + pair['question'] + '\nOptions:\n' +
                  '\n'.join(f'{k}. {v}' for k, v in options.items()) +
                  '\nOutput exactly in this format:\n' +
                  '<one uppercase option letter>\n<reasoning>\n' +
                  'The first line must contain exactly one letter from ' +
                  ', '.join(options) + '. Put all reasoning only on following lines.\n' +
                  'Do not put any text before the answer letter.')
        if self.provider == 'random':
            answer = self.rng.choice(list(options))
            return {'answer': answer, 'raw_text': answer, 'error': None}
        if self.provider == 'local_transformers':
            content = [{'type': 'text', 'text': prompt}]
            if side != 'T':
                content.insert(0, {'type': 'image', 'image': pair[f'{side}_resolved_path']})
            messages = [{'role': 'user', 'content': content}]
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors='pt')
            inputs = inputs.to(self.model.device)
            generated_ids = self.model.generate(
                **inputs, max_new_tokens=self.cfg.get('max_tokens', 64))
            new_ids = generated_ids[:, inputs.input_ids.shape[1]:]
            text = self.processor.batch_decode(new_ids, skip_special_tokens=True)[0]
            answer = parse_answer(text, options)
            return {'answer': answer, 'raw_text': text, 'error': None if answer else 'invalid_answer'}
        uri = None
        if side != 'T':
            path = Path(pair[f'{side}_resolved_path'])
            mime = mimetypes.guess_type(path.name)[0] or 'image/png'
            uri = f'data:{mime};base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
        kwargs = dict(model=self.cfg['model_name'], temperature=self.cfg.get('temperature', 0.0),
                      max_tokens=self.cfg.get('max_tokens', 64), timeout=timeout)
        if self.provider in ('openai', 'openrouter'):
            content = [{'type': 'text', 'text': prompt}]
            if uri:
                content.insert(0, {'type': 'image_url', 'image_url': {'url': uri}})
            response = self.client.chat.completions.create(
                messages=[{'role': 'user', 'content': content}], **kwargs)
            text = response.model_dump()['choices'][0]['message'].get('content') or ''
        else:
            content = [{'text': prompt}]
            if uri:
                content.insert(0, {'image': uri})
            response = self.dashscope.MultiModalConversation.call(
                api_key=self.key, messages=[{'role': 'user', 'content': content}], **kwargs)
            if response.status_code != 200:
                raise RuntimeError(f'DashScope status {response.status_code}: {response.message}')
            text = ''.join(x.get('text', '') for x in response.output.choices[0].message.content)
        answer = parse_answer(text, options)
        return {'answer': answer, 'raw_text': text, 'error': None if answer else 'invalid_answer'}


def query_with_retries(backend, pair, side, timeout, retries):
    result = None
    for attempt in range(retries + 1):
        try:
            result = backend.query(pair, side, timeout)
        except Exception as exc:
            result = {'answer': None, 'raw_text': '', 'error': f'{type(exc).__name__}: {exc}'}
        if not result['error']:
            break
        if attempt < retries:
            time.sleep(min(2 ** attempt, 8))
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


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=here / 'config.yaml')
    parser.add_argument('--dataset-json', type=Path)
    parser.add_argument('--images-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--runs', type=int)
    parser.add_argument('--sample-limit', type=int, default=0)
    parser.add_argument('--timeout', type=float)
    parser.add_argument('--retry-times', type=int)
    parser.add_argument('--dry-run', action='store_true', help='Validate all selected pairs without model calls')
    parser.add_argument('--random-baseline', action='store_true', help='Offline pipeline check; no model/API calls')
    args = parser.parse_args()
    if args.sample_limit < 0:
        parser.error('--sample-limit must be >= 0')
    if args.random_baseline:
        cfg = {'experiment': {}, 'models': {'active': 'random', 'random': {'provider': 'random', 'model_name': 'random-baseline', 'seed': 42}}}
    else:
        import yaml
        cfg = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    ecfg = cfg.get('experiment', {})
    dataset_json = args.dataset_json or Path(ecfg.get('dataset_json', here.parent / 'dataset/all_samples_merged.json'))
    images_dir = args.images_dir or Path(ecfg.get('images_dir', here.parent / 'dataset/images_new'))
    pairs = load_pairs(dataset_json, images_dir)
    if args.sample_limit:
        pairs = pairs[:args.sample_limit]
    if not pairs:
        parser.error('No samples selected')
    mcfg = cfg['models'][cfg['models']['active']]
    run_stamp = datetime.now().strftime('%Y%m%d%H')
    run_name = f'eval_{model_label(mcfg)}_{run_stamp}'
    logs_dir = here / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f'{run_name}.log'
    log_file = log_path.open('a', encoding='utf-8', buffering=1)
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    print(f'Run: {run_name}')
    print(f'Log: {log_path.resolve()}')
    if args.dry_run:
        print(f'Validated {len(pairs)} pairs / {2 * len(pairs)} images. No model calls made.')
        return
    runs = args.runs if args.runs is not None else int(ecfg.get('runs', 1))
    timeout = args.timeout if args.timeout is not None else float(ecfg.get('timeout_seconds', 60))
    retries = args.retry_times if args.retry_times is not None else int(ecfg.get('retry_times', 2))
    if runs < 1 or timeout <= 0 or retries < 0:
        parser.error('runs/timeout must be positive and retry-times nonnegative')
    backend = Backend(mcfg)
    output_root = here.parent / 'results'
    output = args.output_dir or output_root / run_name
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'results.json').exists():
        parser.error('Output already contains results.json; choose a new output directory')
    records = []
    metadata = {'generated_at': datetime.now(timezone.utc).isoformat(),
                'dataset_json': str(dataset_json.resolve()), 'images_dir': str(images_dir.resolve()),
                'model': mcfg.get('model_name'), 'provider': mcfg['provider'],
                'planned_pairs': len(pairs), 'runs': runs, 'status': 'running',
                'metric_policy': 'Acc/PairAcc/meanAcc use valid O+CF pairs; BR/LPD/LBR use original-correct predictions; TOR additionally requires valid T different from CF_answer. Errors excluded and reported. Zero denominator => null.'}
    try:
        for run in range(1, runs + 1):
            for index, pair in enumerate(pairs, 1):
                predictions = {side: query_with_retries(backend, pair, side, timeout, retries) for side in ('O', 'CF', 'T')}
                records.append(make_record(pair, run, predictions))
                save_output(output, records, metadata)
                print(f'Run {run}/{runs} pair {index}/{len(pairs)} {pair["id"]}: {records[-1]["category"] or "request/parse failure"}', flush=True)
    except BaseException:
        metadata['status'] = 'interrupted'
        save_output(output, records, metadata)
        raise
    metadata['status'] = 'complete'
    result = save_output(output, records, metadata)
    print(json.dumps(result['metrics'], indent=2))
    print(f'Saved: {output.resolve()}')


if __name__ == '__main__':
    main()
