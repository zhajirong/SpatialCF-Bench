"""P4 shared I/O and frozen protocol. Importing this module never loads CUDA."""
from __future__ import annotations
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
from contextlib import contextmanager
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ARMS = ['p0_baseline', 'p1_visual_no_prior', 'p2_fewshot3', 'p3_cot']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.chmod(0o644)
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def config():
    return read(HERE / 'config.json')


def root():
    return Path(config()['output_root'])


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluator():
    return load_module('p4_frozen_eval', root() / 'inputs/eval_v2.py')


def protocol():
    import yaml
    return yaml.safe_load((root() / 'inputs/p0_baseline.yaml').read_text())


def pairs(split):
    return read(root() / 'data' / f'{split}_pairs.json')


def examples(split):
    return [json.loads(x) for x in (root() / 'data' / f'{split}.jsonl').read_text().splitlines()]


def host_guard():
    if socket.gethostname() != config()['allowed_host']:
        raise RuntimeError('P4 GPU work is permitted only on configured compute host; use SSH. No local GPU fallback.')


def cuda_guard():
    host_guard()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible or ',' in visible or visible == '-1':
        raise RuntimeError('Select exactly one reserved configured compute host GPU using CUDA_VISIBLE_DEVICES.')


@contextmanager
def lock(path, blocking=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield


def verify_seal(images=False):
    manifest = read(root() / 'data_manifest.json')
    for relative, expected in manifest['files'].items():
        if sha(root() / relative) != expected:
            raise RuntimeError(f'Frozen input changed: {relative}')
    if sha(HERE / 'config.json') != manifest['config_sha256']:
        raise RuntimeError('Frozen P4 configuration changed. Create a new versioned run, do not reuse this split/run.')
    if images:
        for item in read(root() / 'inputs/image_audit.json'):
            path = Path(config()['images_dir']) / Path(item['name']).name
            if sha(path) != item['sha256']:
                raise RuntimeError(f'Image changed: {path}')
    return manifest


def bind_runtime():
    """Prevent silently resuming an adapter or predictions with different code."""
    verify_seal()
    signature = {p.name: sha(p) for p in sorted(HERE.glob('*.py')) if p.name != 'test_p4.py'}
    signature['config.json'] = sha(HERE / 'config.json')
    signature['data_manifest.json'] = sha(root() / 'data_manifest.json')
    target = root() / 'runtime_signature.json'
    with lock(root() / '.signature.lock', blocking=True):
        if target.exists():
            if read(target) != signature:
                raise RuntimeError('Code/data changed since P4 execution started; refuse to mix runs.')
        else:
            write(target, signature)
    return signature


def model_fingerprint():
    path = Path(config()['model_path'])
    index = read(path / 'model.safetensors.index.json')
    files = sorted(set(index['weight_map'].values()))
    # Stat plus immutable resolved paths; full weight hashing is separate from image audit.
    return {'path': str(path), 'resolved_path': str(path.resolve()),
            'config_sha256': sha(path / 'config.json'),
            'index_sha256': sha(path / 'model.safetensors.index.json'),
            'weight_files': [{'name': name, 'resolved_path': str((path / name).resolve()),
                              'size': (path / name).stat().st_size,
                              'mtime_ns': (path / name).stat().st_mtime_ns}
                             for name in files]}


def environment():
    import importlib.metadata
    import sys
    import peft
    return {'time': now(), 'host': socket.gethostname(), 'python': sys.executable,
            'peft_source': peft.__file__,
            'packages': {p: importlib.metadata.version(p) for p in
                         ['torch', 'transformers', 'peft', 'accelerate', 'safetensors', 'numpy', 'Pillow']}}


def verify_preflight():
    result = read(root() / 'preflight/CPU_COMPLETE.json')
    if not result['passed']:
        raise RuntimeError('CPU preflight did not pass.')
    for name, expected in result['code_sha256'].items():
        if sha(HERE / name) != expected:
            raise RuntimeError(f'Code changed after CPU validation: {name}; rerun test_p4.py.')
    if environment()['packages'] != result['environment']['packages']:
        raise RuntimeError('Package versions changed after CPU preflight; validate this environment again.')
    if model_fingerprint() != result['model_fingerprint']:
        raise RuntimeError('Base model fingerprint changed after preflight.')
