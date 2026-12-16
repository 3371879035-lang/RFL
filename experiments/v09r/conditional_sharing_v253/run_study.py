"""Paired real four-action episodes; ground truth stays with this simulator/recorder."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[k]="1"
import gzip,hashlib,importlib.util,json,sys,time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch
from network import HERE,V251,make,copy_memory,core
sp=importlib.util.spec_from_file_location("v253_old_play",V251/"experiment.py")
base=importlib.util.module_from_spec(sp);sys.modules[sp.name]=base;sp.loader.exec_module(base)
world,play=base.world,base.play
C=json.loads((HERE/"contract.json").read_bytes());OUT=HERE/"run1";ALL=np.arange(16)
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def store(p,d):
    with p.open("x",encoding="utf8") as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def setup(f,seed):
    if f in world.FAMILIES:return world.setup(f,seed)
    s,h=world.setup("single",seed); r=np.random.default_rng(np.random.SeedSequence([25361023,seed]))
    if f=="random_four_cell":
        i,j=r.choice(4,2,replace=False).tolist();v=r.uniform(.1,.9,4).tolist()
        prob=[v[2*((a>>i)&1)+((a>>j)&1)] for a in range(16)];h.update(positions=[i,j],rates=v,harmful_levels=[])
        del h["p_good"],h["p_bad"]
    else:
        ids=r.choice(4,3,replace=False).tolist();levels=r.integers(2,size=3).tolist()
        prob=[h["p_bad"] if sum(((a>>i)&1)==lv for i,lv in zip(ids,levels))%2 else h["p_good"] for a in range(16)]
        h.update(positions=ids,harmful_levels=levels)
    h["probabilities"]=prob
    return s,h
def future(seed,rep):
    rm,rt,rn=[np.random.default_rng(v) for v in np.random.SeedSequence([2531901,seed,rep]).spawn(3)]
    l=rm.integers(0,16,64);r=rm.integers(0,15,64);r+=r>=l
    return dict(menus=np.sort(np.column_stack((l,r)),axis=1).tolist(),ties=rt.random(72).tolist(),u=rn.random(72).tolist())
def snap(m,weights):
    w,_,mu=m.prediction()
    return {"mu":mu.tolist(),**({"w":w.tolist()} if weights else {})}
def run_arm(memory,probs,inp,practice):
    m=copy_memory(memory);rows=[];history={}
    for t in range(72):
        if t==8 or t==40:history[str(16+t)]=snap(m,t==8)
        if t<8 and practice is not None:a=practice[t]
        else:a=core.choose_max(m.prediction()[2],ALL if t<8 else inp["menus"][t-8],inp["ties"][t])
        code=play(a,probs,inp["u"][t]);rows.append(code);m.observe(code>>1,code&1)
    assert m.num_real==88 and np.all(m.n.sum(1)==88)
    return dict(raw=rows,snap=history)
CACHED={}
def one(index):
    fi,k=index;f=C["families"][fi]; seed=25350001+10000*fi+k
    torch.set_num_threads(1)
    if not CACHED:
        for name in C["arms"]:CACHED[name]=make(name)
    sch,h=setup(f,seed);pu=h.pop("uniforms")[:16];probs=h["probabilities"]
    prefix=[play(a,probs,u) for a,u in zip(sch["prefix"],pu)]
    focal=world.focal_fail([(v>>1,v&1) for v in prefix])
    init={}
    for name,(_,m) in CACHED.items():
        n=copy_memory(m)
        for code in prefix:n.observe(code>>1,code&1)
        init[name]=n
    reps=[];phys=16
    for rep in range(C["replicas"]):
        inp=future(seed,rep);out={}
        for regime in C["schedules"]:
            fixed=sch["balanced"] if regime=="balanced" and focal is not None else None
            out[regime]={}
            for name in C["arms"]:
                out[regime][name]=run_arm(init[name],probs,inp,fixed)
                phys+=len(out[regime][name]["raw"])
        reps.append(dict(inputs=inp,arms=out))
    row=dict(seed=seed,family=f,truth=h,common=prefix,prefix_u=pu,balanced=sch["balanced"],focal=focal,reps=reps)
    with gzip.open(OUT/"data"/f"{f}_{seed}.json.gz","xt",encoding="utf8",compresslevel=2) as z:json.dump(row,z,separators=(",",":"),allow_nan=False)
    return phys,int(focal is not None)
def main():
    OUT.mkdir();(OUT/"data").mkdir(); t=time.perf_counter()
    modules=[Path(getattr(m,"__file__")) for m in tuple(sys.modules.values()) if getattr(m,"__file__",None) and str(HERE.parent) in str(m.__file__) and str(m.__file__).endswith(".py")]
    files=[HERE/f for f in ("MATH.md","contract.json","network.py","run_study.py","test_math.py")]+modules+[base.V250/"run1/model.pt"]
    pins={str(p):sha(p) for p in files}
    for name in C["arms"]:
        n,_=make(name);torch.save(n.state_dict(),OUT/(name+".pt"))
        n.load_state_dict(torch.load(OUT/(name+".pt"),weights_only=True,map_location="cpu"))
    store(OUT/"start.json",dict(utc=utc(),inputs=pins,checkpoint_sha={p.name:sha(p) for p in OUT.glob("*.pt")}))
    idx=[(i,k) for k in range(C["n"]) for i in range(len(C["families"]))]
    ne,inc=0,0
    with ProcessPoolExecutor(max_workers=C["budget"]["workers"]) as pool:
        for i,(n,b) in enumerate(pool.map(one,idx,chunksize=2),1):
            ne+=n;inc+=b
            if i%224==0:print(f"{i}/{len(idx)} {time.perf_counter()-t:.1f}s",flush=True)
    assert all(sha(p)==v for p,v in pins.items()) and ne==C["budget"]["max_real_episodes"]
    out=dict(worlds=len(idx),prefix_incidents=inc,actual_task_episodes=ne,primitive_steps=ne*4,real_prefix_executions=len(idx)*16,optimizer_steps=0,seconds=time.perf_counter()-t,utc=utc());store(OUT/"native.json",out);print(out,flush=True)
if __name__=="__main__":main()
