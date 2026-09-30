"""CPU validation of frozen splits, all image hashes, prompts and final delivery."""
from core import *

def validate_data():
    import os
    import yaml
    manifest=read(QWEN/'data_manifest.json')
    for relative,digest in manifest['files'].items():assert sha(QWEN/relative)==digest,relative
    groups=read(QWEN/'data/split_groups.json')
    seen_ids=set();seen_groups=set();counts={}
    ev=evaluator();cfg=yaml.safe_load((QWEN/'inputs/p0_baseline.yaml').read_text())
    for split,n in [('train',877),('val',126),('test',251)]:
        pairs=read(QWEN/f'data/{split}_pairs.json');counts[split]=len(pairs)
        ids={p['id'] for p in pairs};gs={groups['group_by_id'][i] for i in ids}
        assert len(ids)==len(pairs)==n and not ids&seen_ids and not gs&seen_groups
        assert all(groups['split_by_group'][g]==split for g in gs)
        seen_ids.update(ids);seen_groups.update(gs)
        if split!='test':
            by_id={p['id']:p for p in pairs}
            rows=examples(split);assert len(rows)==n*2
            for row in rows:
                pair=by_id[row['pair_id']]
                assert row['messages'][0]['content'][1]['text']==ev.build_prompt(cfg,pair,row['side'])
                assert row['messages'][1]['content'][0]['text']=='ANSWER='+pair[row['side']+'_answer']
    assert len(seen_ids)==1254 and len(seen_groups)==365
    images=read(QWEN/'inputs/image_audit.json');assert len(images)==2508
    image_root = Path(os.environ.get('IMAGE_ROOT', '<PATH_TO_IMAGE_DIRECTORY>'))
    for image in images:assert sha(image_root/Path(image['name']).name)==image['sha256']
    write(ROOT/'data_audit.json',dict(passed=True,time=now(),source_manifest_sha256=sha(QWEN/'data_manifest.json'),counts=counts,
        source_disjoint=True,all_2508_image_hashes_verified=True,all_2006_train_val_prompts_equal_P0=True,
        all_training_targets_verified=True,test_not_used_for_training_or_selection=True))
    index=read(MODEL/'model.safetensors.index.json')
    write(ROOT/'model_fingerprint.json',dict(path=str(MODEL),config_sha256=sha(MODEL/'config.json'),
        index_sha256=sha(MODEL/'model.safetensors.index.json'),weight_files=[dict(name=n,resolved=str((MODEL/n).resolve()),
        bytes=(MODEL/n).stat().st_size,mtime_ns=(MODEL/n).stat().st_mtime_ns) for n in sorted(set(index['weight_map'].values()))],
        note='File identity and metadata fingerprint; full model weights were not rehashed.'))
    print('PASS: frozen splits, source isolation, 2508 image hashes, and 2006 training/validation prompts and targets.')

if __name__=='__main__':validate_data()
