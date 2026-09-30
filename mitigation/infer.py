"""InternVL3.5-8B P0/P1/P2/P3 and validation-selected P4 on the fixed test set."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import os
import time
from core import *
from protocol.run_enhancement import content_for, cot_prediction, DEMO_IDS

@contextmanager
def lock(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

class Backend:
    provider='local_transformers'
    run_label='InternVL3.5-8B'
    def __init__(self,output,adapter=None):
        import yaml
        from PIL import Image
        self.ev=evaluator();self.output=output;self.arm='p0_baseline';self.cpu_images={}
        self.cfg={a:yaml.safe_load((BASELINE/f'configs/{a}.yaml').read_text()) for a in ARMS[:-1]}
        pairs=self.ev.load_pairs(QWEN/'inputs/samples_1254.json',Path(os.environ.get('IMAGE_ROOT', '<PATH_TO_IMAGE_DIRECTORY>')))
        self.pairs={p['id']:p for p in pairs};self.demos=[self.pairs[i] for i in DEMO_IDS]
        self.model,self.tokenizer,loading=load_model(adapter=adapter)
        self.model.eval();self.model.language_model.config.use_cache=True
        sys.path.insert(0,str(PROJECT/'spatiolm_eval'))
        from preprocessing import load_image
        self.load_image=load_image
        original=self.model.generate
        def capture(*args,**kwargs):
            self.input_tokens=kwargs['input_ids'].shape[-1]
            result=original(*args,**kwargs);self.output_tokens=result.shape[-1]
            return result
        self.model.generate=capture
        import torch
        write(output/f'workers/gpu_{os.environ["CUDA_VISIBLE_DEVICES"]}.json',dict(time=now(),pid=os.getpid(),
            loading_info=loading,allocated_mib=torch.cuda.memory_allocated()/2**20,
            parameters=sum(p.numel() for p in self.model.parameters()),adapter=str(adapter) if adapter else None))

    def pixels(self,path):
        from PIL import Image
        if path not in self.cpu_images:
            if len(self.cpu_images)>10:
                fixed={d[f'{s}_resolved_path'] for d in self.demos for s in ['O','CF']}
                self.cpu_images={k:v for k,v in self.cpu_images.items() if k in fixed}
            with Image.open(path) as im:self.cpu_images[path]=self.load_image(im.convert('RGB'),input_size=448,max_num=6)
        return self.cpu_images[path]

    def query(self,pair,side,timeout,strict=False):
        import torch
        arm='p0_baseline' if self.arm=='p4_lora' or side=='T' else self.arm
        content=content_for(self.ev,self.cfg[arm],self.cfg['p0_baseline'],self.demos,pair,side,arm,strict)
        parts=[];images=[]
        for part in content:
            if part['type']=='image':parts.append('<image>');images.append(self.pixels(part['image']))
            else:parts.append(part['text'])
        question='\n'.join(parts);counts=[len(x) for x in images]
        assert len(images)==(0 if side=='T' else 7 if arm=='p2_fewshot3' else 1)
        pixels=torch.cat(images).to(device='cuda',dtype=torch.bfloat16) if images else None
        torch.cuda.reset_peak_memory_stats();started=time.monotonic()
        with torch.inference_mode():
            raw=self.model.chat(self.tokenizer,pixels,question,dict(max_new_tokens=1200,do_sample=False,
                num_beams=1,max_time=timeout,pad_token_id=self.tokenizer.pad_token_id),num_patches_list=counts,history=None)
        details=dict(input_tokens=self.input_tokens,output_tokens=self.output_tokens,image_count=len(images),num_patches_list=counts,
            generation_seconds=time.monotonic()-started,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
            request_sha256=hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest())
        finish='length' if self.output_tokens>=1200 else None
        result=(cot_prediction(self.ev,raw,pair['options'],finish,**details) if arm=='p3_cot' and side!='T'
                else self.ev.prediction(raw,pair['options'],finish,**details))
        request=self.output/f'requests/{self.arm}_{side}_{"retry" if strict else "normal"}.json'
        if not request.exists():write(request,dict(id=pair['id'],content=content,chat_question=question,
            num_patches_list=counts,system_message=self.model.system_message))
        del pixels
        torch.cuda.empty_cache()
        return result

def prepare_queue(output,arms,smoke=False):
    with lock(output/'.queue.lock'):
        if (output/'queue.json').exists():return
        if smoke:
            train=read(QWEN/'data/train_pairs.json')
            tiles={t['id']:max(t['O'],t['CF']) for t in read(BASELINE/'inputs/tile_counts.json')}
            ids=[max((p['id'] for p in train if p['id'] not in DEMO_IDS),key=lambda i:tiles[i])]
        else:ids=[p['id'] for p in read(QWEN/'data/test_pairs.json')]
        write(output/'queue.json',[dict(id=i,arm=a,status='pending') for i in ids for a in arms])

def claim(output,allow_fewshot):
    with lock(output/'.queue.lock'):
        queue=read(output/'queue.json')
        for index,task in enumerate(queue):
            if task['status']=='complete':continue
            if task['arm']=='p2_fewshot3' and not allow_fewshot:continue
            if task['status']=='running':
                try:os.kill(task['pid'],0)
                except ProcessLookupError:task['status']='pending'
                else:continue
            task.update(status='running',pid=os.getpid(),time=now(),gpu=os.environ['CUDA_VISIBLE_DEVICES'])
            write(output/'queue.json',queue);return index,dict(task)
    return None

def run_pair(backend,task):
    output=backend.output;ev=backend.ev;arm=task['arm'];sid=task['id'];pair=backend.pairs[sid]
    target=output/f'records/{arm}/{sid}.json';partial=target.with_suffix('.partial.json')
    if target.exists():return read(target)
    preds=read(partial) if partial.exists() else {};backend.arm=arm
    for side in ['O','CF','T']:
        if side in preds:continue
        timeout=600 if side!='T' and arm=='p2_fewshot3' else 120
        if side=='T':
            cache=output/f'text_cache/{sid}.json'
            with lock(output/f'locks/text_{sid}.lock'):
                if cache.exists():pred=read(cache)
                else:
                    pred=ev.query_with_retries(backend,pair,side,timeout,2,2,8)
                    if pred.get('error_type')!='inference':write(cache,pred)
        else:pred=ev.query_with_retries(backend,pair,side,timeout,2,2,8)
        if pred.get('error_type')=='inference':
            write(output/f'errors/{sid}_{arm}_{side}_{os.getpid()}.json',pred)
            raise RuntimeError(pred['error'])
        preds[side]=pred;write(partial,preds)
        print(f'{now()} {arm}/{sid}/{side}: {pred["answer"]} peak={pred.get("peak_allocated_mib")}',flush=True)
    record=ev.make_record(pair,1,preds)
    record['provenance']=dict(model=backend.run_label,arm=arm,revision=REVISION,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],time=now(),preprocessing='448px max_num=6 plus thumbnail; matches SpatioLM',
        model_signature=read(output/'model_signature.json'))
    write(target,record);partial.unlink(missing_ok=True);return record

def infer(mode='base',smoke=False,allow_fewshot=False):
    guard();adapter=None
    output=ROOT/(('smoke_baseline' if mode=='base' else 'smoke_inference') if smoke else ('baseline' if mode=='base' else 'evaluation'))
    output.mkdir(parents=True,exist_ok=True)
    signature=dict(repo='OpenGVLab/InternVL3_5-8B',revision=REVISION,
        code={p.name:sha(p) for p in [HERE/'core.py',HERE/'infer.py',HERE/'protocol/run_enhancement.py',PROJECT/'spatiolm_eval/preprocessing.py']},
        configs={a:sha(BASELINE/f'configs/{a}.yaml') for a in ARMS[:-1]},
        test_split=sha(QWEN/'data/test_pairs.json'),samples=sha(QWEN/'inputs/samples_1254.json'))
    if mode=='p4':
        trained=read(ROOT/('smoke_training' if smoke else 'training')/'COMPLETE.json')
        adapter=ROOT/'smoke_training/checkpoint-2' if smoke else Path(trained['adapter'])
        signature.update(adapter_model=sha(adapter/'adapter_model.safetensors'),adapter_config=sha(adapter/'adapter_config.json'))
        if smoke:
            import torch
            from safetensors.torch import load_file
            assert any(bool(torch.count_nonzero(v)) for k,v in load_file(str(adapter/'adapter_model.safetensors')).items() if 'lora_B' in k)
        else:assert signature['adapter_model']==trained['adapter_sha256']
        write(output/'adapter_signature.json',{k:signature[k] for k in ['adapter_model','adapter_config']})
    with lock(output/'.signature.lock'):
        if (output/'model_signature.json').exists():assert read(output/'model_signature.json')==signature
        else:write(output/'model_signature.json',signature)
    arms=ARMS[:-1] if mode=='base' else ['p4_lora']
    prepare_queue(output,arms,smoke)
    backend=Backend(output,adapter)
    while task:=claim(output,allow_fewshot):
        index,entry=task;record=run_pair(backend,entry)
        with lock(output/'.queue.lock'):
            queue=read(output/'queue.json');queue[index].update(status='complete',time=now());write(output/'queue.json',queue)
    if smoke:
        queue=read(output/'queue.json');assert all(t['status']=='complete' for t in queue)
        rs=[read(output/f'records/{t["arm"]}/{t["id"]}.json') for t in queue]
        assert all(p['answer'] in 'ABCD' for r in rs for p in r['predictions'].values())
        write(output/'COMPLETE.json',dict(passed=True,mode=mode,train_only=True,time=now(),
            arms=arms,max_peak_mib=max(p['peak_allocated_mib'] for r in rs for p in r['predictions'].values())))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['base','p4'],default='base')
    p.add_argument('--smoke',action='store_true');p.add_argument('--allow-fewshot',action='store_true');a=p.parse_args()
    infer(a.mode,a.smoke,a.allow_fewshot)
