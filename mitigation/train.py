"""DDP with exact global batches of 16 for any 1..7 available configured compute host GPUs."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
from core import *

def run(smoke=False):
    guard()
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from transformers import set_seed, get_cosine_schedule_with_warmup
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    rank, world, local = (int(os.environ.get(k, d)) for k,d in [('RANK','0'),('WORLD_SIZE','1'),('LOCAL_RANK','0')])
    assert 1 <= world <= 7
    torch.set_num_threads(4)
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    if world>1:
        dist.init_process_group('nccl', timeout=timedelta(minutes=30), device_id=device)
    barrier = dist.barrier if world>1 else lambda: None
    output = ROOT/('smoke_training' if smoke else 'training')
    output.mkdir(parents=True, exist_ok=True)
    if (output/'COMPLETE.json').exists():
        return
    if not smoke:
        bind()
        assert read(ROOT/'smoke_training/COMPLETE.json')['passed']
    set_seed(SEED)
    model, tokenizer, info = load_model(local, train=True)
    wrapped = loss_module(model)
    ddp = DDP(wrapped, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False) if world>1 else wrapped
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=17, num_training_steps=330)
    train_rows, val_rows = examples('train'), examples('val')
    assert len(train_rows)==1754 and len(val_rows)==252
    if rank==0:
        import importlib.metadata
        write(output/'environment.json', dict(time=now(), host=socket.gethostname(), world_size=world,
            visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], trainable_parameters=sum(p.numel() for p in params),
            lora=LORA, global_batch=16, epochs=3, steps=330, seed=SEED, learning_rate=5e-5,
            weight_decay=0.01, warmup_steps=17, sequence_limit=4096,
            preprocessing='native 448px dynamic max_num=6 plus thumbnail; same train/val/test',
            uneven_rank_weighting='loss * world_size / actual_global_batch; DDP mean yields exact sample mean',
            packages={p:importlib.metadata.version(p) for p in ['torch','transformers','peft','numpy','Pillow']},
            loading_info=info, test_examples_used=0))
    # Different dropout RNG on each rank; data order uses a separate fixed generator.
    set_seed(SEED+rank)
    global_step, best_loss, best_path = 0, math.inf, None
    checkpoints=sorted([p for p in output.glob('checkpoint-*') if (p/'COMPLETE.json').exists()],
                       key=lambda p:int(p.name.split('-')[-1]))
    if checkpoints and not smoke:
        checkpoint=checkpoints[-1]
        state=read(checkpoint/'COMPLETE.json')
        assert state['world_size']==world, 'Resume with the saved world size.'
        set_peft_model_state_dict(model.language_model, load_file(str(checkpoint/'adapter_model.safetensors')))
        saved=torch.load(checkpoint/'optimizer.pt',map_location='cpu',weights_only=False)
        optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
        global_step=state['global_step']; best_loss=state['best_val_loss'] if state['best_val_loss'] is not None else math.inf
        best_path=state['best_checkpoint']
        rng=torch.load(checkpoint/f'rng_{rank}.pt',map_location='cpu',weights_only=False)
        random.setstate(rng['python']); np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch']); torch.cuda.set_rng_state(rng['cuda'],device)
    def checkpoint_save(val_loss=None):
        nonlocal best_loss,best_path
        path=output/f'checkpoint-{global_step}'
        path.mkdir(exist_ok=True)
        if val_loss is not None and val_loss < best_loss:
            best_loss,best_path=val_loss,str(path)
        if rank==0:
            model.language_model.save_pretrained(path)
            torch.save(dict(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()),path/'optimizer.pt')
        torch.save(dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                        cuda=torch.cuda.get_rng_state(device)),path/f'rng_{rank}.pt')
        barrier()
        if rank==0:
            write(path/'COMPLETE.json',dict(time=now(),global_step=global_step,world_size=world,
                  best_val_loss=best_loss if math.isfinite(best_loss) else None,best_checkpoint=best_path,val_loss=val_loss))
            old=sorted([p for p in output.glob('checkpoint-*') if (p/'COMPLETE.json').exists()],
                       key=lambda p:int(p.name.split('-')[-1]))
            for p in old[:-2]:
                if str(p)!=best_path:
                    shutil.rmtree(p)
        barrier()
    start_time=time.monotonic()
    # Smoke includes the maximum seven-patch native input, without opening test examples.
    if smoke:
        tiles={p['id']:max(p['O'],p['CF']) for p in read(BASELINE/'inputs/tile_counts.json')}
        selected=sorted(train_rows,key=lambda r:tiles[r['pair_id']],reverse=True)[:16]
        orders=[list(range(16)),list(reversed(range(16)))]
        working_rows=selected
    else:
        orders=[]
        for epoch in range(3):
            g=torch.Generator().manual_seed(SEED+epoch)
            indices=torch.randperm(len(train_rows),generator=g).tolist()
            orders.extend(indices[i:i+16] for i in range(0,len(indices),16))
        assert len(orders)==330
        working_rows=train_rows
    gradients_checked=False
    for step,indices in enumerate(orders):
        if step<global_step:
            continue
        started=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        local_indices=indices[rank::world]
        assert local_indices
        loss_sum=torch.zeros((),device=device)
        seen=[]
        for j,index in enumerate(local_indices):
            row=working_rows[index]
            batch=to_device(encode(model,tokenizer,row),device)
            context=ddp.no_sync() if world>1 and j<len(local_indices)-1 else nullcontext()
            with context:
                loss=ddp(**batch)
                (loss*world/len(indices)).backward()
            loss_sum+=loss.detach()
            seen.append(row['id'])
            write(output/f'rank_{rank}_progress.json',dict(time=now(),step=step,example=j+1,
                  local_examples=len(local_indices),id=row['id'],sequence=batch['input_ids'].shape[1],
                  peak_mib=torch.cuda.max_memory_allocated()/2**20))
            del batch,loss
        if not gradients_checked:
            nonzero=sum(int(bool(torch.count_nonzero(p.grad))) for p in params if p.grad is not None)
            assert nonzero and all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)
            assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
            write(output/f'gradient_check_{rank}.json',dict(passed=True,nonzero_tensors=nonzero,ids=seen,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20))
            gradients_checked=True
        grad_norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        optimizer.step(); scheduler.step(); global_step=step+1
        if world>1:
            dist.all_reduce(loss_sum)
        if rank==0:
            progress=dict(time=now(),global_step=global_step,max_steps=len(orders),epoch=global_step/110,
                loss=float(loss_sum)/len(indices),grad_norm=float(grad_norm),learning_rate=scheduler.get_last_lr()[0],
                update_seconds=time.monotonic()-started,elapsed_seconds=time.monotonic()-start_time,
                world_size=world,global_batch=len(indices),best_val_loss=best_loss if math.isfinite(best_loss) else None)
            write(output/'progress.json',progress)
            with (output/'metrics.jsonl').open('a') as f: f.write(json.dumps(progress)+'\n')
            print(json.dumps(progress),flush=True)
        if smoke or global_step%110==0:
            model.language_model.eval()
            validation=val_rows[:max(world,2)] if smoke else val_rows
            totals=torch.zeros(2,device=device,dtype=torch.float64)
            with torch.no_grad():
                for j,row in enumerate(validation[rank::world]):
                    batch=to_device(encode(model,tokenizer,row),device)
                    vloss=wrapped(**batch)
                    if smoke and j==0:
                        hidden=[]
                        head=model.language_model.get_output_embeddings()
                        hook=head.register_forward_pre_hook(lambda m,args:hidden.append(args[0].detach().cpu()))
                        selected=wrapped(**batch)
                        full=wrapped(**batch,full_logits=True)
                        hook.remove()
                        positions=torch.where(batch['labels'][0,1:]!=-100)[0].cpu()
                        assert torch.equal(hidden[0],hidden[1][:,positions]), 'Different hidden states at supervised positions'
                        # Isolate the projection from model forward. In FP32, full and selective
                        # GEMMs must give the same masked CE. BF16 shape rounding is recorded,
                        # not used as a correctness tolerance for the training objective.
                        fp32_check=None
                        if rank==0:
                            import torch.nn.functional as F
                            weight=head.weight.float()
                            h=hidden[1].to(device=device,dtype=torch.float32)
                            targets=batch['labels'][0,positions.to(device)+1]
                            a=F.cross_entropy(F.linear(h[:,positions.to(device)],weight)[0],targets)
                            b=F.cross_entropy(F.linear(h,weight)[0,positions.to(device)],targets)
                            assert torch.allclose(a,b,atol=1e-4,rtol=1e-5),(a,b)
                            fp32_check=dict(selected=float(a),full=float(b),passed=True)
                            del weight,h,a,b
                        write(output/f'loss_equivalence_{rank}.json',dict(passed=True,selected=float(selected),full=float(full),
                            identical_supervised_hidden_states=True,fp32_projection_check=fp32_check,
                            bf16_absolute_loss_difference=abs(float(selected)-float(full)),
                            note='Same masked CE mathematically; BF16 GEMM shape rounding is not bitwise equivalent.'))
                    totals[0]+=vloss; totals[1]+=1
                    if j%10==0:
                        write(output/f'validation_rank_{rank}.json',dict(time=now(),completed=j+1,total=len(validation[rank::world])))
                    del batch
            if world>1: dist.all_reduce(totals)
            vloss=float(totals[0]/totals[1]); assert int(totals[1])==len(validation)
            if rank==0:
                with (output/'validation.jsonl').open('a') as f:
                    f.write(json.dumps(dict(step=global_step,val_loss=vloss,examples=len(validation),time=now()))+'\n')
            checkpoint_save(vloss)
            model.language_model.train()
        elif global_step%25==0:
            checkpoint_save()
    # Exact adapter equality across all ranks; fresh inference process reloads selected adapter.
    state=get_peft_model_state_dict(model.language_model)
    digest=hashlib.sha256(b''.join(v.detach().cpu().float().numpy().tobytes() for k,v in sorted(state.items()))).hexdigest()
    digests=[None]*world
    if world>1: dist.all_gather_object(digests,digest)
    else: digests=[digest]
    assert len(set(digests))==1
    if rank==0:
        best=output/'best_adapter'
        best.mkdir(exist_ok=True)
        for name in ['adapter_config.json','adapter_model.safetensors']:
            shutil.copy2(Path(best_path)/name,best/name)
        write(output/'COMPLETE.json',dict(passed=True,smoke=smoke,time=now(),steps=global_step,
            best_val_loss=best_loss,best_checkpoint=best_path,adapter=str(best),world_size=world,
            adapter_sha256=sha(best/'adapter_model.safetensors'),all_rank_adapters_equal=True,
            train_examples=1754 if not smoke else 16,val_examples=252 if not smoke else len(validation),
            test_examples_used=0,selection='minimum epoch validation assistant-only cross entropy'))
    barrier()
    if world>1: dist.destroy_process_group()

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args().smoke)
