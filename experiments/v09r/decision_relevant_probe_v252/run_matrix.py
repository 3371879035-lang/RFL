"""Two prospectively fixed workloads, one real prefix, paid forks, no weight training."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
import gzip,hashlib,importlib.util,json,sys,time
from pathlib import Path
import numpy as np
import torch
from proposal import (core,HERE,V251,V250,frozen,copy_memory,RelevantPractice,ALL,
                      posterior_moments,after_all,stabilizer)
sp=importlib.util.spec_from_file_location("v252_parent_run",V251/"experiment.py");old=importlib.util.module_from_spec(sp)
sys.modules[sp.name]=old;sp.loader.exec_module(old)
C=json.loads((HERE/"contract.json").read_bytes())
POL=C["policies"];OUT=HERE/"run1";F=C["worlds"]
store=old.store;sha=old.sha
def dumpz(p,d):
    with gzip.open(p,'xt',encoding='utf8',compresslevel=2) as z:json.dump(d,z,separators=(',',':'),allow_nan=False)

def branch(mem,act,inputs,prob):
    m=copy_memory(mem)
    code=old.play(act,prob,inputs["u"][0]);old.reply(m,code)
    rows=[code]
    for j,menu in enumerate(inputs["menus"],1):
        a=old.choose(m,menu,inputs["tie"][j][4])
        code=old.play(a,prob,inputs["u"][j]);old.reply(m,code);rows.append(code)
    assert m.num_real==56
    return rows

def one(arg):
    fi,j=arg;fam=F[fi];seed=25240001+10000*fi+j;fn=f"{fam}_{seed}"
    torch.set_num_threads(1);net=frozen();model=RelevantPractice(net);wh=old.old.parent.old.weight_hash(net)
    assert not any(p.requires_grad for p in model.parameters())
    mem=core.FactorMemory(net);sch,h=old.world.setup(fam,seed);prob=h["probabilities"]
    past=[];f=None
    for e in range(23):
        if e==16:f=old.world.focal_fail([(x>>1,x%2) for x in past])
        a=sch["prefix"][e] if e<16 else old.choose(mem,ALL,sch["tie"][e][4])
        c=old.play(a,prob,h["uniforms"][e]);old.reply(mem,c);past.append(c)
    g=old.choose(mem,ALL,sch["tie"][23][4])
    pair=sorted(np.random.default_rng(np.random.SeedSequence([25213117,seed])).choice(16,2,replace=False).tolist())
    z={};blind=None;n=np.bincount(np.array(past)//2,minlength=16);s=np.bincount(np.array(past)//2,weights=np.array(past)%2,minlength=16)
    if f is not None:parts=(*posterior_moments(mem),after_all(mem))
    for mode,p in (("uniform",None),("repeat",pair)):
        if f is None:
            z[mode]=dict(roots=[g],candidates={},policies={pl:g for pl in POL},simulator_worlds=0,simulator_choice_reads=0);continue
        streams=[np.random.default_rng(a) for a in np.random.SeedSequence([2529201,seed]).spawn(2)]
        pick=model(mem,g,sch["tie"][23][3],next(a for a in sch["balanced"] if a!=g),p,parts,blind,streams)
        aa=pick["candidates"];st=stabilizer(n,s,g,p)
        pick["old_new_equivalent"]=bool(np.any(st[:,aa["old"]]==aa["relevant"]))
        pick["cost_new_equivalent"]=bool(np.any(st[:,aa["cost"]]==aa["relevant"]))
        pick["symmetries"]=len(st);assert set(pick["policies"])==set(POL)
        if mode=="uniform":blind=aa["relevant"]
        z[mode]=pick
    assert mem.num_real==23 and wh==old.old.parent.old.weight_hash(net)
    store(OUT/"decisions"/(fn+".json"),dict(family=fam,seed=seed,weights=wh,pair=pair,past=past,focal=f,
                diag_tie=sch["diagnostic"],common_tie=sch["tie"][23],decision=z))
    reps=[];leg={};roots=0;shadow=0
    for rep in range(C["replicas"]):
        base=old.future_inputs(seed,rep,sch,h)
        flag=(np.random.default_rng(np.random.SeedSequence([252717,seed,rep])).random(32)<.5).tolist()
        menus=[pair if r else a for r,a in zip(flag,base["menus"])]
        rec=dict(base=base,repeat_flags=flag,work={})
        for mode,inp in (("uniform",base),("repeat",{**base,"menus":menus})):
            acts=z[mode]["roots"]
            rec["work"][mode]=[branch(mem,a,inp,prob) for a in acts];roots+=len(acts)
            if j<24 and rep==0:
                leg[mode]={name:old.legacy(name,sch,h,inp) for name in old.LEG}
        reps.append(rec)
    assert wh==old.old.parent.old.weight_hash(net) and mem.num_real==23
    dumpz(OUT/"data"/(fn+".json.gz"),dict(family=fam,seed=seed,pair=pair,
       decision_sha=sha(OUT/"decisions"/(fn+".json")),hidden={k:v for k,v in h.items() if k!="uniforms"},
       prefix=sch["prefix"],history_u=h["uniforms"][:23],history_tie=sch["tie"][:23],
       reps=reps,legacy=leg))
    oldruns=sum(len(v) for v in leg.values())
    return np.array([1,int(f is not None),23+33*roots,oldruns*56,roots,oldruns,sum(v["simulator_worlds"] for v in z.values()),
                     sum(v["simulator_choice_reads"] for v in z.values())])
def main():
    OUT.mkdir();(OUT/"decisions").mkdir();(OUT/"data").mkdir()
    start=time.monotonic()
    paths=[HERE/k for k in ("MATH.md","contract.json","proposal.py","run_matrix.py","test_math.py")]
    oldpins=json.loads((V251/"run1/start.json").read_bytes())["inputs"]
    paths+=list(map(Path,oldpins))
    pins={str(p):sha(p) for p in paths}
    assert all(pins[p]==h for p,h in oldpins.items())
    store(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins))
    totals=np.zeros(8,int);jobs=[(i,j) for j in range(C["n_per_family"]) for i in range(5)]
    with ProcessPoolExecutor(max_workers=C["resources"]["workers"]) as pool:
        for ix,rr in enumerate(pool.map(one,jobs),1):
            totals+=rr
            if ix%160==0:print(f"{ix}/{len(jobs)} {time.monotonic()-start:.1f}s",flush=True)
    worlds,inc,ep,leg,roots,lr,imag,calls=map(int,totals)
    assert worlds==960 and ep<=C["resources"]["max_core_real_episodes"] and leg==40320
    assert all(sha(p)==v for p,v in pins.items())
    ans=dict(worlds=worlds,eligible=inc,workloads_per_world=2,core_episodes=ep,legacy_episodes=leg,
          actual_episodes=ep+leg,primitive_steps=4*(ep+leg),actual_distinct_root_executions=roots,legacy_runs=lr,
          posterior_world_draws_by_workload=imag,imagined_comparisons= calls,parameter_updates=0,
          elapsed_s=time.monotonic()-start,finished=datetime.now(timezone.utc).isoformat())
    store(OUT/"native.json",ans);print(json.dumps(ans),flush=True)
if __name__=="__main__":main()
