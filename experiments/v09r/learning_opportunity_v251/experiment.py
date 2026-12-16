"""Exclusive finite local matrix. Each candidate with each continuation is actually stepped."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import gzip, hashlib, importlib.util, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import numpy as np
import torch
from ancestor import HERE,V250,core,copy_memory,frozen
from head import LearningOpportunity,ALL
import world
sp=importlib.util.spec_from_file_location("parent250_run",V250/"experiment.py")
old=importlib.util.module_from_spec(sp);sys.modules[sp.name]=old;sp.loader.exec_module(old)
C=json.loads((HERE/"contract.json").read_bytes())
OUT=HERE/"run1"
POL=("ordinary","always_b","static32","static8","learning")
LEG=("v235_age","short4","v249")
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def store(p,o):
    with p.open("x",encoding="utf8") as f:json.dump(o,f,ensure_ascii=False,allow_nan=False,indent=2)
def utc():return datetime.now(timezone.utc).isoformat()

def play(plan,prob,u):
    env=world.Episode(prob,u)
    raw=0
    for t in range(4):
        a=(int(plan)>>t)&1
        _,facts,terminal=env.step(a)
        raw|=env.actions[-1]<<t
        assert terminal==(t==3) and (terminal or facts==[0.,0.])
    return raw*2+int(facts[0])

def reply(m,code):m.observe(code>>1,code&1)
def choose(m,menu,tie):return core.choose_max(m.prediction()[2],menu,tie)
def future_inputs(seed,rep,s,h):
    if not rep:return dict(menus=s["menus"],u=h["uniforms"][23:56],tie=s["tie"][23:56])
    rm,ry,rt=[np.random.default_rng(z) for z in np.random.SeedSequence([2518181,seed,rep]).spawn(3)]
    l=rm.integers(0,16,32);r=rm.integers(0,15,32);r+=r>=l
    return dict(menus=np.sort(np.column_stack((l,r)),axis=1).tolist(),u=ry.random(33).tolist(),tie=rt.random((33,5)).tolist())

def suffix(m,act,inp,prob):
    single=play(act,prob,inp["u"][0])
    m=copy_memory(m);reply(m,single)
    base=m.prediction()[2]; learn=[]; frozen_rows=[]
    for t,menu in enumerate(inp["menus"],1):
        tie=inp["tie"][t][4]
        a=choose(m,menu,tie);af=core.choose_max(base,menu,tie)
        code=play(a,prob,inp["u"][t]); reply(m,code)
        learn.append(code);frozen_rows.append(play(af,prob,inp["u"][t]))
    assert m.num_real==56
    return dict(root=single,learn=learn,fixed=frozen_rows)

def legacy(name,s,h,inp):
    model,mem=old.make_arm(name);before=old.parent.old.weight_hash(model)
    records=[]
    for t in range(56):
        menu=ALL if t<24 else inp["menus"][t-24]
        force=s["prefix"][t] if t<16 else None
        if t<23: ties=s["tie"][t];u=h["uniforms"][t]
        else: ties=inp["tie"][t-23];u=inp["u"][t-23]
        env=world.Episode(h["probabilities"],u);x=env.obs()
        viable=list(menu);actual=0
        for j in range(4):
            pred=model(x,old.G,mem,"age_only") if name=="v235_age" else model(x,old.G,mem)
            if force is not None:a=(force>>j)&1
            else:a=old.legacy_action(name,pred,sorted({(p>>j)&1 for p in viable}),ties[j])
            viable=[v for v in viable if (v>>j)&1==a]
            nx,fb,terminal=env.step(a);actual|=a<<j
            ev=dict(id=str(4*t+j),source=x,action=a,feedback=fb,next=nx,terminal=terminal)
            if name=="v235_age":mem.observe(ev["id"],x,a,fb,nx,terminal,pred)
            elif name=="v249":mem.observe_scored(ev,old.G,pred)
            else:mem.observe(ev)
            x=nx
        assert viable==[actual] and terminal
        records.append(actual*2+int(fb[0]))
    assert old.parent.old.weight_hash(model)==before
    return dict(weights=before,actual=records)

def one(args):
    fi,j=args; seed=25110001+fi*10000+j;fam=C["families"][fi]; nm=f"{fam}_{seed}"
    torch.set_num_threads(1)
    net=frozen();head=LearningOpportunity(net)
    wh=old.parent.old.weight_hash(net)
    mem=core.FactorMemory(net)
    sch,h=world.setup(fam,seed)
    prob=h["probabilities"];past=[];f=None
    for t in range(23):
        if t==16:f=world.focal_fail([(v>>1,v&1) for v in past])
        a=sch["prefix"][t] if t<16 else choose(mem,ALL,sch["tie"][t][4])
        code=play(a,prob,h["uniforms"][t]);reply(mem,code);past.append(code)
    if f is None:
        decision=dict(g=choose(mem,ALL,sch["tie"][23][4]),b=None,choices={p:0 for p in POL})
    else:
        streams=[np.random.default_rng(z) for z in np.random.SeedSequence([25072991,seed]).spawn(2)]
        decision=head(mem,sch["tie"][23][4],sch["tie"][23][3],streams,C["structure_paths_per_batch"])
    assert mem.num_real==23 and np.all(mem.n.sum(1)==23) and wh==old.parent.old.weight_hash(net)
    # This artifact is written before any actual branch result is obtained.
    store(OUT/"decisions"/(nm+".json"),dict(family=fam,seed=seed,real_history=past,focal=f,
            weights=wh,decision=decision,diagnostic_tie=sch["diagnostic"]))
    reps=[]; ref={}; branches=1+int(f is not None)
    for rep in range(C["replicas"]):
        inp=future_inputs(seed,rep,sch,h)
        actions=[decision["g"]] if f is None else [decision["g"],decision["b"]]
        res=[suffix(mem,a,inp,prob) for a in actions]
        reps.append(dict(inputs=inp,branches=res))
        if rep==0 and j<32:
            for name in LEG:ref[name]=legacy(name,sch,h,inp)
    assert mem.num_real==23 and wh==old.parent.old.weight_hash(net)
    data=dict(family=fam,seed=seed,decision_sha=sha(OUT/"decisions"/(nm+".json")),
              hidden={k:v for k,v in h.items() if k!="uniforms"},prefix_u=h["uniforms"][:23],
              prefix_schedule=sch["prefix"],prefix_tie=sch["tie"][:23],reps=reps,legacy=ref)
    with gzip.open(OUT/"captures"/(nm+".json.gz"),"xt",encoding="utf8",compresslevel=2) as z:
        json.dump(data,z,separators=(",",":"),allow_nan=False)
    return np.array([1,int(f is not None),23+C["replicas"]*branches*(1+2*32),len(ref)*56,branches*C["replicas"],len(ref)])

def main():
    OUT.mkdir();(OUT/"decisions").mkdir();(OUT/"captures").mkdir()
    oldpins=json.loads((V250/"run1/start.json").read_bytes())["inputs"]
    src=[HERE/k for k in ("MATH.md","contract.json","ancestor.py","head.py","experiment.py","test_math.py")]
    src.extend([V250/"experiment.py",V250/"program.py",V250/"world.py",V250/"run1/model.pt",old.parent.CHECKPOINT,old.OLD/"run1/model.pt",old.parent.V248/"contract.json"])
    for m in tuple(sys.modules.values()):
        p=getattr(m,"__file__",None)
        if p and Path(p).suffix==".py" and V250.parent in Path(p).resolve().parents and HERE not in Path(p).resolve().parents:src.append(Path(p).resolve())
    pins={str(p):sha(p) for p in src}
    assert all(v==oldpins[k] for k,v in pins.items() if k in oldpins)
    start=time.perf_counter();store(OUT/"start.json",dict(utc=utc(),inputs=pins,field_unit="world seed"))
    total=np.zeros(6,dtype=int)
    tasks=[(i,k) for k in range(C["n_per_family"]) for i in range(5)]
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        for j,row in enumerate(pool.map(one,tasks,chunksize=1),1):
            total+=row
            if j%160==0:print(f"{j}/{len(tasks)} worlds stored, {time.perf_counter()-start:.1f}s",flush=True)
    n,inc,coreep,legep,roots,leg=map(int,total);eps=coreep+legep
    assert n==960 and leg==480 and legep==26880 and coreep<=C["budgets"]["core_max_episodes"]
    assert all(sha(k)==v for k,v in pins.items())
    ans=dict(worlds=n,actual_prefix_incidents=inc,core_actual_episodes=coreep,legacy_actual_episodes=legep,
             physical_episodes=eps,primitive_steps=4*eps,actual_roots=roots,legacy_runs=leg,parameter_updates=0,
             imagined_worlds=inc*512,imagined_root_branches=inc*512*2,imagined_future_choices_per_readout=inc*512*2*32,
             elapsed_s=time.perf_counter()-start,end_utc=utc(),pins=len(pins))
    store(OUT/"native.json",ans);print(json.dumps(ans),flush=True)
if __name__=="__main__":main()
