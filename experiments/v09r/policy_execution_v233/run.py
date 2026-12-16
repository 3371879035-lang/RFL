"""One budgeted experiment; workers are independent domain/training-seed units."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def write(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def verify():
    pins=json.loads((HERE/'input_pins.json').read_text(encoding='utf-8'))
    changed=[p for p,h in pins.items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
    if changed: raise RuntimeError(repr(changed))
    return len(pins)

def loaded_sources():
    result={};virtual={}
    for name,mod in list(sys.modules.items()):
        path=getattr(mod,'__file__',None)
        if not path: continue
        path=Path(path).resolve()
        if path.is_relative_to(ROOT) and path.suffix=='.py':
            if path.is_file():
                result[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                virtual[name]=str(getattr(mod,'__file__',None))
    pins=json.loads((HERE/'input_pins.json').read_text(encoding='utf-8'))
    assert all(pins.get(p)==h for p,h in result.items())
    return dict(physical=result,virtual_module_paths=virtual)

def worker(cap,domain,seed,smoke=False):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    from core import GROUPS,P,count_parameters,fingerprint
    from learning import Agent
    d=cap/f'{domain}_{seed}';d.mkdir(exist_ok=False)
    start=time.time()
    try:
        bank=P.MapBank(ROOT/'experiments/v09r/spatial_feedback_v178/evidence_prepare/maps') if domain=='pursuit' else None
        evaluations={};costs={};counts={};parameters={};initial={};memory={}
        rounds=1 if smoke else 6
        # One live agent per process; no artificial 5x memory footprint.
        offset=seed%len(GROUPS);order=GROUPS[offset:]+GROUPS[:offset]
        write(d/'process.json',dict(pid=os.getpid(),domain=domain,seed=seed,start=start,order=order,smoke=smoke))
        for group in order:
            a=Agent(domain,seed,group,bank)
            parameters[group]=count_parameters(a.state.net);initial[group]=fingerprint(a.state.net)
            costs[group]=0.
            for r in range(rounds+1):
                if r:
                    t=time.perf_counter();receipt=a.train_round(d,r,updates=32 if smoke else 256)
                    costs[group]+=time.perf_counter()-t
                    write(d/f'{group}_round{r:04d}.json',dict(receipt=receipt,training_seconds=costs[group]))
                if r in ((0,1) if smoke else (0,3,6)):
                    phase='v233-smoke' if smoke else 'v233-report'
                    n=4 if smoke else 64
                    result={'deploy':a.evaluate(n,0.,phase=phase,execution='deploy')}
                    if r==rounds and not smoke:
                        if group in ('Q-reference','temporal-AWR'):
                            result['greedy']=dict(result['deploy'],reused_deploy=True)
                        else:
                            result['greedy']=a.evaluate(n,0.,phase=phase,execution='greedy')
                    evaluations.setdefault(str(r),{})[group]=result
                    write(d/f'{group}_evaluation{r:04d}.json',dict(round=r,results=result))
            counts[group]=dict(a.counts);memory[group]=len(a.memory_bank.nodes)
            torch.save(a.checkpoint(),d/f'{group}_final.pt')
            del a;gc.collect()
            print(domain,seed,group,'complete',round(costs[group],2),flush=True)
        assert len({initial[g] for g in GROUPS if g!='Q-reference'})==1
        assert len({parameters[g] for g in GROUPS if g!='Q-reference'})==1
        write(d/'result.json',dict(domain=domain,seed=seed,evaluations=evaluations,training_seconds=costs,
                                  counts=counts,memory_nodes=memory,parameters=parameters,initial=initial,
                                  loaded_sources=loaded_sources(),seconds=time.time()-start))
        write(d/'exit.json',dict(exit_code=0,input_count=verify(),seconds=time.time()-start,retry=0))
    except BaseException:
        write(d/'failure.json',dict(error=traceback.format_exc(),seconds=time.time()-start,retry=0));raise

def main(smoke=False):
    cap=HERE/('smoke_run1' if smoke else 'pilot_run1');cap.mkdir(exist_ok=False)
    start=time.time();count=verify()
    contract=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    write(cap/'claim.json',dict(start=start,contract=contract,input_count=count,smoke=smoke))
    children=[];handles=[]
    try:
        cases=[('generic',1009)] if smoke else [(d,s) for d in ('generic','pursuit') for s in (317,331,337)]
        for domain,seed in cases:
            out=(cap/f'{domain}_{seed}.stdout.log').open('xb');err=(cap/f'{domain}_{seed}.stderr.log').open('xb')
            handles.extend((out,err))
            args=[sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'--worker',domain,'--seed',str(seed)]
            if smoke:args.append('--smoke')
            children.append(subprocess.Popen(args,cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW))
        write(cap/'processes.json',dict(supervisor=os.getpid(),pids=[p.pid for p in children]))
        while any(p.poll() is None for p in children):
            if any(p.poll() not in (None,0) for p in children): raise RuntimeError('Worker failed; partial evidence retained')
            if time.time()-start>(600 if smoke else 3600): raise TimeoutError('Fixed wall budget reached; no retry')
            time.sleep(5)
        if any(p.returncode!=0 for p in children):raise RuntimeError('Worker failed at completion')
        write(cap/'exit.json',dict(exit_code=0,seconds=time.time()-start,input_count=verify(),retries=0))
    except BaseException:
        write(cap/'failure.json',dict(error=traceback.format_exc(),seconds=time.time()-start,retries=0));raise
    finally:
        for p in children:
            if p.poll() is None:
                subprocess.run(['taskkill.exe','/PID',str(p.pid),'/T','/F'],capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
        for h in handles:h.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker');parser.add_argument('--seed',type=int)
    parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    if args.worker:worker(HERE/('smoke_run1' if args.smoke else 'pilot_run1'),args.worker,args.seed,args.smoke)
    else:main(args.smoke)
