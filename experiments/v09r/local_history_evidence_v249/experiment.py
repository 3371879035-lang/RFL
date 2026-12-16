"""Paired, online local CPU experiment. Run once into a new output directory."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent


def read(p):
    return Path(p).read_bytes()


def write_json(p, d):
    with Path(p).open('x', encoding='utf8') as f:
        json.dump(d, f, ensure_ascii=False, indent=2, allow_nan=False)


def sha(p):
    return hashlib.sha256(read(p)).hexdigest()


def worker(task, seed, c, output):
    import torch
    import program as pro
    torch.set_num_threads(c['torch_threads_per_worker'])
    world_module = pro.old.previous.load_module('v249_env', HERE.parent/'transfer_credit_program_v238/tasks.py')
    older = json.loads(read(pro.V248/'contract.json'))
    out = Path(output)/f'{task}_{seed}'
    out.mkdir()
    totals = []
    for arm in c['arms']:
        t0 = time.monotonic()
        model = pro.old.load_net(pro.CHECKPOINT)
        is_mix = arm in ('fixed_half','local_evidence')
        if is_mix:
            model = pro.load_candidate(Path(output)/'model.pt')
            memory = pro.EvidenceMemory(model.core)
        elif arm == 'v235_age':
            model, memory, qmode = pro.old.previous.make_backbone('v235_soft', older)
        else:
            if arm == 'short4':
                model = pro.old.OutcomeValueNet(**{**model.config, 'time_constant':c['learner']['short']})
            memory = pro.old.OutcomeMemory(model)
        before = pro.old.weight_hash(model)
        assert not any(p.requires_grad for p in model.parameters())
        world = world_module.World(task, seed, c['episodes'])
        rng = np.random.default_rng(seed+c['action_seed_offset'])
        scores = []; n = 0
        with gzip.open(out/(arm+'.jsonl.gz'),'xt',encoding='utf8',compresslevel=2) as f:
            for ep in range(c['episodes']):
                x, g = world.reset(ep)
                step = 0
                while True:
                    if is_mix:
                        pred = model(x, g, memory, feedback=(arm=='local_evidence'))
                    elif arm == 'v235_age':
                        pred = model(x, g, memory, qmode)
                    else:
                        pred = model(x, g, memory)
                    if arm == 'v235_age':
                        p = pro.old.execution_policy(pred, 0).numpy().astype(float)
                    else:
                        m = pred['mean'].numpy()
                        p = (m==m.max()).astype(float)
                    p /= p.sum()
                    draw = float(rng.random())
                    a = int(np.searchsorted(np.cumsum(p), draw, side='right'))
                    nxt, facts, terminal, score = world.step(a)
                    event = dict(id=str(n),source=x.tolist(),action=a,feedback=facts.tolist(),
                                 next=nxt.tolist(),terminal=bool(terminal))
                    credit = None
                    if is_mix:
                        credit = memory.observe_scored(event, g, pred)
                        view = {k:v.tolist() for k,v in pred.items()}
                    elif arm == 'v235_age':
                        memory.observe(str(n), x, a, facts, nxt, terminal, pred)
                        view = {'q':pred['q'].tolist()}
                    else:
                        memory.observe(event)
                        view = {'mean':pred['mean'].tolist()}
                    row = dict(ep=ep,step=step,event=event,goal=g.tolist(),policy=p.tolist(),draw=draw,
                               value_before=view,completed_score=credit,score=float(score))
                    f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    n += 1; step += 1; x = nxt
                    if terminal:
                        scores.append(float(score)); break
        after = pro.old.weight_hash(model)
        assert before == after
        totals.append(dict(task=task,seed=seed,arm=arm,events=n,episodes=len(scores),
                           successes=int(sum(scores)),wall_s=time.monotonic()-t0,
                           weights_before=before,weights_after=after,
                           nparameters=sum(p.numel() for p in model.parameters()),
                           score_rows=len(memory.deltas) if is_mix else 0))
    write_json(out/'runs.json',totals)
    return totals


def main():
    import torch
    import program as pro
    c = json.loads(read(HERE/'contract.json'))
    out = HERE/c['output']; out.mkdir()
    t0 = time.monotonic()
    baseline_pins = json.loads(read(pro.V248/'mean_run1/inputs.json'))
    assert all(sha(p)==h for p,h in baseline_pins.items())
    pins = {**baseline_pins, **{str(HERE/p):sha(HERE/p) for p in
            ('MATH.md','contract.json','program.py','experiment.py','test_math.py')}}
    write_json(out/'inputs.json',pins)
    core = pro.old.load_net(pro.CHECKPOINT)
    net = pro.EvidenceRead(core, c['learner']['short'], c['learner']['score_memory'])
    with (out/'model.pt').open('xb') as f:
        torch.save(dict(core_config=core.config,short=c['learner']['short'],
                        score_age=c['learner']['score_memory'],state_dict=net.state_dict()),f)
    assert pro.old.weight_hash(pro.load_candidate(out/'model.pt')) == pro.old.weight_hash(net)
    write_json(out/'start.json',dict(started_utc=datetime.now(timezone.utc).isoformat(),
               base_hash=pro.old.weight_hash(core),model_hash=pro.old.weight_hash(net),
               contract_sha256=sha(HERE/'contract.json')))
    runs = []
    with ProcessPoolExecutor(max_workers=c['workers']) as pool:
        jobs = [pool.submit(worker,t,s,c,str(out)) for s in range(c['seed_first'],c['seed_last_inclusive']+1) for t in c['tasks']]
        for i,f in enumerate(as_completed(jobs),1):
            runs.extend(f.result())
            if i%32 == 0:
                print(f'{i}/{len(jobs)} task-seeds complete, {time.monotonic()-t0:.1f}s',flush=True)
    ep = sum(r['episodes'] for r in runs); ev = sum(r['events'] for r in runs)
    assert (len(runs), ep, ev)==(c['runs_total'],c['episodes_total'],c['actions_total'])
    assert all(sha(p)==h for p,h in pins.items())
    result = dict(runs=len(runs),episodes=ep,actions=ev,parameter_updates=0,inputs_unchanged=len(pins),
                  runtime_seconds=time.monotonic()-t0,ended_utc=datetime.now(timezone.utc).isoformat())
    write_json(out/'native.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
