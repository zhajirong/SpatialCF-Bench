"""Freeze group-disjoint splits without consulting previous predictions (CPU only)."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import shutil
from common import HERE, config, root, read, write, sha, now, load_module, evaluator, protocol, verify_seal


def make_split(all_pairs, labels, cfg):
    groups = defaultdict(list)
    for p, group in zip(all_pairs, labels):
        groups[group].append(p)
    forced = {g for p, g in zip(all_pairs, labels) if p['id'] in cfg['demo_ids']}
    # Deterministic random group assignment, then pick the closest category/size balance.
    # Objective uses only source membership and annotation categories, never predictions.
    names = ['train', 'val', 'test']
    fractions = [cfg['split_fractions'][n] for n in names]
    totals = Counter((axis, p[axis]) for p in all_pairs for axis in ['bias_spatial', 'bias_reason'])
    rng = random.Random(cfg['seed'])
    best = None
    for trial in range(20000):
        assignment = {g: ('train' if g in forced else rng.choices(names, fractions)[0]) for g in sorted(groups)}
        counts = {s: Counter() for s in names}
        sizes = Counter()
        for g, members in groups.items():
            s = assignment[g]
            sizes[s] += len(members)
            counts[s].update((axis, p[axis]) for p in members for axis in ['bias_spatial', 'bias_reason'])
        score = sum(10 * ((sizes[s] - len(all_pairs) * cfg['split_fractions'][s]) /
                           (len(all_pairs) * cfg['split_fractions'][s])) ** 2 for s in names)
        score += sum(((counts[s][key] - total * cfg['split_fractions'][s]) /
                      max(1, total * cfg['split_fractions'][s])) ** 2
                     for s in names for key, total in totals.items()) / len(totals)
        if best is None or score < best[0]:
            best = (score, assignment, trial)
    score, assignment, trial = best
    return {s: [p for p, g in zip(all_pairs, labels) if assignment[g] == s] for s in names}, {
        'algorithm': '20000 seeded group assignments; minimize count/category imbalance only',
        'selected_trial': trial, 'balance_objective': score, 'forced_train_groups': sorted(forced),
        'group_by_id': {p['id']: f'group_{g:04d}' for p, g in zip(all_pairs, labels)},
        'split_by_group': {f'group_{g:04d}': s for g, s in assignment.items()}}


def prepare():
    cfg, out = config(), root()
    if (out / 'data_manifest.json').exists():
        verify_seal(images=True)
        print('Already frozen; verified existing inputs. No split was regenerated.')
        return
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'Nonempty unsealed output directory: {out}; inspect before preparing.')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'inputs').mkdir()
    (out / 'data').mkdir()
    previous = Path(cfg['baseline_root'])
    for name in ['samples_1254.json', 'image_audit.json', 'eval_v2.py']:
        shutil.copy2(previous / 'inputs' / name, out / 'inputs' / name)
    shutil.copy2(previous / 'configs/p0_baseline.yaml', out / 'inputs/p0_baseline.yaml')
    shutil.copy2(HERE / 'config.json', out / 'inputs/p4_config.json')
    # Freeze the source-group implementation too.
    shutil.copy2(previous / 'code/run_enhancement.py', out / 'inputs/source_group_implementation.py')
    grouping = load_module('p4_source_groups', out / 'inputs/source_group_implementation.py')
    all_pairs = read(out / 'inputs/samples_1254.json')
    audit = read(out / 'inputs/image_audit.json')
    assert len({p['id'] for p in all_pairs}) == len(all_pairs) == 1254
    for image in audit:
        assert sha(Path(cfg['images_dir']) / Path(image['name']).name) == image['sha256'], image['name']
    labels = grouping.source_groups(all_pairs, audit, sequence=True)
    splits, group_info = make_split(all_pairs, labels, cfg)
    groups = group_info['group_by_id']
    summary = {}
    ev, prompt_cfg = evaluator(), protocol()
    for split, selected in splits.items():
        write(out / 'data' / f'{split}_pairs.json', selected)
        rows = []
        for pair in selected:
            for side in ['O', 'CF']:
                prompt = ev.build_prompt(prompt_cfg, pair, side)
                rows.append({'id': f'{pair["id"]}:{side}', 'pair_id': pair['id'], 'side': side,
                    'group': groups[pair['id']], 'messages': [
                        {'role': 'user', 'content': [
                            {'type': 'image', 'image': str(Path(cfg['images_dir']) / Path(pair[f'{side}_image_path']).name)},
                            {'type': 'text', 'text': prompt}]},
                        {'role': 'assistant', 'content': [{'type': 'text', 'text': f'ANSWER={pair[f"{side}_answer"]}'}]}]})
        (out / 'data' / f'{split}.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
        summary[split] = {'pairs': len(selected), 'image_examples': len(rows),
            'source_groups': len({groups[p['id']] for p in selected}),
            'spatial_counts': dict(Counter(p['bias_spatial'] for p in selected)),
            'reason_counts': dict(Counter(p['bias_reason'] for p in selected)),
            'answer_counts': dict(Counter(p[f'{side}_answer'] for p in selected for side in ['O', 'CF'])),
            'non_flip_ids': [p['id'] for p in selected if p['O_answer'] == p['CF_answer']]}
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        assert not ({groups[p['id']] for p in splits[a]} & {groups[p['id']] for p in splits[b]})
    write(out / 'data/split_groups.json', group_info)
    write(out / 'data/split_summary.json', summary)
    write(out / 'data_manifest.json', {'created_at': now(), 'seed': cfg['seed'], 'summary': summary,
        'config_sha256': sha(HERE / 'config.json'),
        'files': {str(p.relative_to(out)): sha(p) for sub in ['inputs', 'data'] for p in sorted((out / sub).iterdir()) if p.is_file()},
        'test_status': 'held out from P4 optimization; retrospective split of previously evaluated data',
        'leakage_policy': 'union O/CF/source SHA256, source filename+dataset, VisDrone sequence; all P2 demo groups forced train',
        'forced_train_ids': [p['id'] for p, g in zip(all_pairs, labels) if g in group_info['forced_train_groups']]})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
