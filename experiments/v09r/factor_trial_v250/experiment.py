"""Paired real interactions. New output per run; policies and evaluator separated."""
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import torch
import program as pro
from world import ALL, Episode, focal_fail, setup

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "local_history_evidence_v249"
spec = importlib.util.spec_from_file_location("v250_old", OLD/"program.py")
parent = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = parent
spec.loader.exec_module(parent)
OUT = HERE/"run1"
LEGACY = ("v235_age","short4","v249")
G = [1.,0.]
C = json.loads((HERE/"contract.json").read_bytes())


def dump(path, data):
    with path.open("x",encoding="utf8") as f:
        json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_arm(name):
    if name=="v249":
        model = parent.load_candidate(OLD/"run1/model.pt")
        return model, parent.EvidenceMemory(model.core)
    if name=="short4":
        orig = parent.old.load_net(parent.CHECKPOINT)
        model = parent.old.OutcomeValueNet(**{**orig.config,"time_constant":4.})
        return model, parent.old.OutcomeMemory(model)
    if name=="v235_age":
        model, mem, mode = parent.old.previous.make_backbone("v235_soft", json.loads((parent.V248/"contract.json").read_bytes()))
        assert mode=="age_only"
        return model, mem
    model = pro.FactorNet()
    model.load_state_dict(torch.load(OUT/"model.pt",map_location="cpu",weights_only=True))
    return model, pro.FactorMemory(model)


def legacy_action(name, pred, allowed, u):
    if name=="v235_age":
        p = parent.old.execution_policy(pred,0).numpy()[allowed].astype(float)
        p /= p.sum()
        return int(allowed[np.searchsorted(np.cumsum(p), u, side="right")])
    return pro.choose_max(pred["mean"].numpy(), allowed, u)


def run_arm(name, schedule, hidden):
    model, mem = make_arm(name)
    before = parent.old.weight_hash(model)
    assert not any(q.requires_grad for q in model.parameters())
    prefix_records, records, snapshots = [], [], {}
    is_old = name in LEGACY
    focal = None
    for ep in range(56):
        if ep==16:
            focal=focal_fail(prefix_records)
        if ep in (16,24) and not is_old:
            snapshots[str(ep)] = mem.snapshot(focal, schedule["diagnostic"])
        tie=schedule["tie"][ep]
        force=schedule["prefix"][ep] if ep<16 else None
        menu=ALL if ep<24 else schedule["menus"][ep-24]
        plan=force
        prechosen=None
        if plan is None and not is_old:
            mode = name if ep<24 and focal is not None else "ordinary"
            if mode in ("random","balanced"):
                plan=schedule[mode][ep-16]
            else:
                scores=mem.trial_scores(mode)
                plan=pro.choose_max(scores, menu, tie[4])
                if 16<=ep<24:
                    prechosen=scores.tolist()
        # The simulator is stepped, never queried for unchosen actions by the learner.
        env=Episode(hidden["probabilities"],hidden["uniforms"][ep])
        x=env.obs()
        viable=list(menu)
        trail=[]
        for j in range(4):
            if is_old:
                pred=(model(x,G,mem,"age_only") if name=="v235_age" else model(x,G,mem))
            if plan is None:
                allowed=sorted({(p>>j)&1 for p in viable})
                a=legacy_action(name,pred,allowed,tie[j])
            else:
                a=(plan>>j)&1
            viable=[p for p in viable if ((p>>j)&1)==a]
            nxt, feedback, terminal=env.step(a)
            if is_old:
                ev=dict(id=str(4*ep+j),source=x,action=a,feedback=feedback,next=nxt,terminal=terminal)
                if name=="v249": mem.observe_scored(ev,G,pred)
                elif name=="short4": mem.observe(ev)
                else: mem.observe(ev["id"],x,a,feedback,nxt,terminal,pred)
            trail.append([x,a,feedback,nxt,terminal])
            x=nxt
        assert terminal and len(viable)==1
        actual=viable[0]
        y=int(feedback[0])
        if not is_old:
            mem.observe(actual,y)
        if ep<16:
            prefix_records.append((actual,y))
        records.append(dict(plan=actual,y=y,events=trail,trial_scores=prechosen))
    after=parent.old.weight_hash(model)
    assert after==before
    return dict(arm=name,weights_before=before,weights_after=after,parameter_count=sum(p.numel() for p in model.parameters()),
                focal=focal,snapshot=snapshots,records=records)


def worker(args):
    family,seed=args
    torch.set_num_threads(1)
    schedule,hidden=setup(family,seed)
    with torch.inference_mode():
        arms=[run_arm(name,schedule,hidden) for name in C["arms"]]
    data=dict(seed=seed,family=family,schedule=schedule,evaluator=hidden,arms=arms)
    with gzip.open(OUT/f"{family}_{seed}.json.gz","xt",encoding="utf8",compresslevel=2) as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
    return len(arms),sum(len(a["records"]) for a in arms),sum(len(r["events"]) for a in arms for r in a["records"])


def main():
    OUT.mkdir()
    t0=time.monotonic()
    source=[HERE/k for k in ("contract.json","MATH.md","experiment.py","program.py","world.py","test_math.py")]
    oldpins=json.loads((OLD/"run1/inputs.json").read_bytes())
    # Use the old source hashes for executed dependencies, not a claim about unrelated files.
    for m in tuple(sys.modules.values()):
        p=getattr(m,"__file__",None)
        if p and Path(p).suffix==".py" and HERE.parent in Path(p).resolve().parents and HERE not in Path(p).resolve().parents:
            p=Path(p).resolve()
            if str(p) in oldpins: assert sha(p)==oldpins[str(p)]
            source.append(p)
    source += [OLD/"run1/model.pt",parent.CHECKPOINT,parent.V248/"contract.json"]
    pins={str(p):sha(p) for p in source}
    dump(OUT/"start.json",dict(start=datetime.now(timezone.utc).isoformat(),inputs=pins))
    net=pro.FactorNet()
    with (OUT/"model.pt").open("xb") as f:
        torch.save(net.state_dict(),f)
    args=[(name,250001+1000*j+k) for k in range(C["n"]) for j,name in enumerate(C["worlds"])]
    totals=np.zeros(3,dtype=int)
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for i,n in enumerate(pool.map(worker,args),1):
            totals+=n
            if i%80==0: print(f"{i}/{len(args)} worlds stored, {time.monotonic()-t0:.1f}s",flush=True)
    runs,eps,steps=totals.tolist()
    assert (eps,steps)==(C["episodes_total"],C["steps_total"])
    assert all(sha(p)==v for p,v in pins.items())
    result=dict(worlds=len(args),runs=runs,episodes=eps,steps=steps,optimizer_steps=0,elapsed_s=time.monotonic()-t0,
                finished=datetime.now(timezone.utc).isoformat(),inputs=len(pins),factor_hash=parent.old.weight_hash(net))
    dump(OUT/"native.json",result)
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    main()
