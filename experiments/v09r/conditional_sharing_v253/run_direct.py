"""Replay only an already observed prefix into memory, then actually step fresh trials and fresh verification."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import gzip,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch
from run_study import HERE,OUT,C,sha,store,utc,play
from network import make,copy_memory
from direct_policy import trial
DD=HERE/"direct1"
CACHED={}
def one(path):
    torch.set_num_threads(1)
    if not CACHED:
        for name in C["arms"]:
            net,m=make(name)
            state=torch.load(OUT/(name+".pt"),weights_only=True,map_location="cpu")
            assert all(torch.equal(v,state[k]) for k,v in net.state_dict().items())
            CACHED[name]=m
    with gzip.open(path,"rt",encoding="utf8") as z:d=json.load(z)
    f=d["family"];seed=d["seed"];focal=d["focal"]
    if focal is None:return 0,0
    h=d["reps"][0]["arms"]["balanced"]
    outcome=d["truth"]["probabilities"]
    common=d["common"]+h[C["arms"][0]]["raw"][:8]
    assert all(d["common"]+x["raw"][:8]==common for x in h.values())
    rt,rp,re=[np.random.default_rng(z) for z in np.random.SeedSequence([25378031,seed]).spawn(3)]
    inputs=dict(order=rt.permutation(10).tolist(),tie=float(rt.random()),practice_tie=rt.random(18).tolist(),slots=rt.permutation([0,1,2]*6).tolist())
    noise=rp.random(18).tolist();fresh=re.random(24).tolist();arms={};n=0
    def execute(a,t):return play(a,outcome,noise[t])
    for name,m0 in CACHED.items():
        m=copy_memory(m0)
        for v in common:m.observe(v>>1,v&1)
        rec=trial(m,focal,inputs,execute)
        # All decisions are final before verification; identical plans in this arm share execution.
        rec["validation"]={str(a):[play(a,outcome,u) for u in fresh] for a in sorted(set(rec["choice"].values()))}
        n+=36+24*len(rec["validation"]);arms[name]=rec
    with gzip.open(DD/"data"/path.name,"xt",encoding="utf8",compresslevel=2) as z:
        json.dump(dict(family=f,seed=seed,focal=focal,source_sha256=sha(path),observed24=common,inputs=inputs,practice_u=noise,verify_u=fresh,arms=arms),z,allow_nan=False,separators=(",",":"))
    return n,1
def main():
    DD.mkdir();(DD/"data").mkdir()
    src=[HERE/p for p in ("direct_policy.py","direct_protocol.md","run_direct.py","selection.json","network.py","run_study.py")]+[OUT/(p+".pt") for p in C["arms"]]+[OUT/"native.json"]
    store(DD/"start.json",dict(utc=utc(),source={p.name:sha(p) for p in src},native_cap=287388))
    t=time.perf_counter();n=w=0
    with ProcessPoolExecutor(max_workers=6) as pool:
        for nn,ww in pool.map(one,sorted((OUT/"data").glob("*.gz")),chunksize=3):n+=nn;w+=ww
    assert w==887 and n<=287388
    res=dict(incident_worlds=w,previous_prefix_episodes_rerun=0,trial_episodes=36*3*w,independent_execution_episodes=n-36*3*w,physical_episodes=n,steps=4*n,weight_updates=0,seconds=time.perf_counter()-t)
    store(DD/"native.json",res);print(res)
if __name__=="__main__":main()
