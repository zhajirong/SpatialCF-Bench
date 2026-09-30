"""Run P4 on all currently usable configured compute host GPUs and evaluate on spare GPUs.

DDP keeps its initial world size for reproducible checkpoint/RNG recovery.
Newly available cards run the four base-model arms concurrently with training.
"""
import fcntl
import subprocess
import time
from core import *

PYTHON = HERE / '.venv/bin/python'
TRAIN_FREE_MIB = 22000
REGULAR_FREE_MIB = 20500
FEWSHOT_FREE_MIB = 24500

def status(stage, **kwargs):
    write(ROOT/'status.json', dict(stage=stage, time=now(), controller_pid=os.getpid(), **kwargs))

def launch(args, log, gpus):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=','.join(map(str,gpus)), PYTORCH_ALLOC_CONF='expandable_segments:True',
               OMP_NUM_THREADS='4', NCCL_P2P_DISABLE='1', TOKENIZERS_PARALLELISM='false')
    with (ROOT/'logs'/log).open('a') as handle:
        return subprocess.Popen([str(PYTHON), *map(str,args)], env=env, stdout=handle,
                                stderr=subprocess.STDOUT, start_new_session=True)

def available():
    result = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free',
                                      '--format=csv,noheader,nounits'], text=True)
    return {int(a):int(b) for a,b in (line.split(',') for line in result.splitlines())}

def count(mode):
    directory = ROOT/('baseline' if mode=='base' else 'evaluation')/'records'
    return sum(not p.name.endswith('.partial.json') for p in directory.glob('*/*.json'))

def pending(mode, fewshot):
    output = ROOT/('baseline' if mode=='base' else 'evaluation')
    if not (output/'queue.json').exists():return True
    return any(t['status']!='complete' and (fewshot or t['arm']!='p2_fewshot3') for t in read(output/'queue.json'))

def main():
    guard();(ROOT/'logs').mkdir(parents=True,exist_ok=True)
    with (ROOT/'.controller.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(ROOT/'data_audit.json')['passed']
        for stage in ['smoke_training','smoke_baseline','smoke_inference']:
            assert read(ROOT/stage/'COMPLETE.json')['passed']
        # Leave headroom above the measured longest native few-shot preflight request.
        fewshot_threshold=max(FEWSHOT_FREE_MIB, int(read(ROOT/'smoke_baseline/COMPLETE.json')['max_peak_mib'])+2000)
        train=None;train_gpus=[];workers={};last_started={}
        if not (ROOT/'training/COMPLETE.json').exists():
            saved=ROOT/'training/environment.json'
            while True:
                free=available();usable=[g for g,m in free.items() if m>=TRAIN_FREE_MIB]
                train_gpus=list(map(int,read(saved)['visible_devices'].split(','))) if saved.exists() else usable
                if train_gpus and set(train_gpus)<=set(usable):break
                status('waiting_for_training_memory',free_mib=free,desired_gpus=train_gpus);time.sleep(20)
            write(ROOT/'training_launch.json',dict(time=now(),gpus=train_gpus,free_mib=free,
                policy='All GPUs with at least 22000 MiB free at launch; fixed world size on resume. Spare cards evaluate baselines.'))
            train=launch(['-m','torch.distributed.run','--standalone',f'--nproc_per_node={len(train_gpus)}',HERE/'train.py'],
                         'training_ddp.log',train_gpus)
        while True:
            if train is not None and train.poll() is not None:
                assert train.returncode==0, f'Training failed ({train.returncode}); checkpoints retained.'
                assert read(ROOT/'training/COMPLETE.json')['steps']==330
                train=None;train_gpus=[]
            for gpu,(process,mode) in list(workers.items()):
                if process.poll() is not None:
                    assert process.returncode==0, f'{mode} GPU {gpu} failed; see worker log; partial outputs retained.'
                    del workers[gpu]
            counts={m:count(m) for m in ['base','p4']}
            if train is None and counts==dict(base=1004,p1=251) and not workers:break
            free=available()
            for gpu,mib in sorted(free.items(),key=lambda x:-x[1]):
                if gpu in train_gpus or gpu in workers or mib<REGULAR_FREE_MIB:continue
                if time.monotonic()-last_started.get(gpu,0)<90:continue
                fewshot=mib>=fewshot_threshold
                # Finish baseline long-context jobs on spacious cards; P4 runs on any regular card.
                if counts['base']<1004 and pending('base',fewshot):mode='base'
                elif train is None and counts['p4']<251 and pending('p4',False):mode='p4'
                else:continue
                args=[HERE/'infer.py','--mode',mode]+(['--allow-fewshot'] if fewshot else [])
                workers[gpu]=(launch(args,f'{mode}_gpu_{gpu}.log',[gpu]),mode);last_started[gpu]=time.monotonic()
            status('training_and_baselines' if train else 'evaluation',training_pid=train.pid if train else None,
                   training_gpus=train_gpus,completed=counts,expected=dict(base=1004,p1=251),free_mib=free,
                   workers={g:dict(pid=p.pid,mode=m) for g,(p,m) in workers.items()})
            time.sleep(20)
        status('experiments_complete',completed=counts)
        write(ROOT/'EXPERIMENTS_COMPLETE.json',dict(time=now(),passed=True,**counts))

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        status('error',error=repr(exc));raise
