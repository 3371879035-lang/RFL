"""Fresh, finite, matched actual episodes. The learner module does not import the world."""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[name]="1"
import hashlib,json,time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch
from trust_net import HERE,V253,TrustNet,EvidenceMemory,POL,core,winner
import run_study as parent
from direct_policy import slate
C=json.loads((HERE/"contract.json").read_bytes());F=C["families"];R=C["replicas"];OUT=HERE/"run1"
ALL=np.arange(16); T=42; MODEL=None
def savejson(p,d):
    with p.open("x",encoding="utf8") as z:json.dump(d,z,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.now(timezone.utc).isoformat()
def future(seed,rep,stream,tickets):
    rm,ry,rt,rb=[np.random.default_rng(z) for z in np.random.SeedSequence([25490329,seed,rep,stream]).spawn(4)]
    a=rm.integers(0,16,T);b=rm.integers(0,15,T);b+=b>=a
    menus=np.sort(np.stack((a,b),axis=1),axis=1)
    return menus,ry.random(T),rt.random(T),rb.permutation(np.repeat(tickets,6))
def step(a,p,u):
    code=parent.play(a,p,u)
    assert code>>1==a
    return code
def one(index):
    global MODEL
    fi,k=index;seed=25470001+10000*fi+k;fam=F[fi];torch.set_num_threads(1)
    if MODEL is None:MODEL=TrustNet()
    sch,h=parent.setup(fam,seed);p=h["probabilities"];common=[];warm=np.zeros((24,8));base=EvidenceMemory(MODEL);focal=None
    for i in range(24):
        if i==16:focal=parent.world.focal_fail([(v>>1,v&1) for v in common])
        f,ss=base.predict(ALL)
        a=sch["prefix"][i] if i<16 else sch["balanced"][i-16] if focal is not None else winner(ss[:,0],sch["tie"][i][4])
        pre=f[a].copy();v=step(a,p,h["uniforms"][i]);common.append(v)
        warm[i]=[*pre,*base.observe(a,v&1,pre)]
    tickets=slate(base.base,focal,sch["diagnostic"]) if focal is not None else [-1]*3
    opt_fixed=np.array(sorted(set(tickets)),dtype=np.int64)
    shp=(2,R,len(POL),T)
    codes=np.full(shp,255,dtype=np.uint8)
    # Columns of quote: pure transfer, direct, old joint, local trust, shared trust,
    # conditional-link trust, probability used by this policy to rank the plan.
    quote=np.full((*shp,3,7),np.nan)
    post=np.full((*shp,2),np.nan);opts=np.full((2,R,T,3),-1,dtype=np.int8)
    menu_u=np.empty((2,R,T));tie_u=menu_u.copy();bals=np.full((2,R,18),-1,dtype=np.int8)
    ne=24
    for reg in range(2):
        for rep in range(R):
            menus,us,ut,scheduled=future(seed,rep,reg,tickets)
            menu_u[reg,rep]=us;tie_u[reg,rep]=ut;bals[reg,rep]=scheduled
            if reg==0 and focal is None:continue
            branches=[(base.fork(),tuple(range(8 if reg==0 else 7)))]
            for t in range(T):
                options=opt_fixed if reg==0 else menus[t];opts[reg,rep,t,:len(options)]=options
                children=[];actual={}
                for mem,policies in branches:
                    fs,scores=mem.predict(options);sub={}
                    for j in policies:
                        col=j if j<7 else 4
                        u=int(np.flatnonzero(options==scheduled[t])[0]) if j==7 and t<18 else winner(scores[:,col],ut[t])
                        quote[reg,rep,j,t,:len(options),:6]=fs
                        quote[reg,rep,j,t,:len(options),6]=scores[:,col]
                        sub.setdefault(u,[]).append(j)
                    for ix,(u,group) in enumerate(sub.items()):
                        mm=mem if ix==len(sub)-1 else mem.fork()
                        a=int(options[u])
                        if a not in actual:actual[a]=step(a,p,us[t]);ne+=1
                        code=actual[a];after=mm.observe(a,code&1,fs[u])
                        for j in group:
                            codes[reg,rep,j,t]=code;post[reg,rep,j,t]=after
                        children.append((mm,group))
                branches=children
            assert all(m.base.num_real==66 and m.n.sum()==66 for m,_ in branches)
    assert base.base.num_real==24 and int(base.n.sum())==24
    used=int((codes!=255).sum())
    with (OUT/"data"/f"{fi}_{seed}.npz").open("xb") as ff:
        np.savez_compressed(ff,world=seed,fi=fi,prob=p,truth_json=json.dumps({a:v for a,v in h.items() if a not in ("probabilities","uniforms")}),
             common=np.array(common,dtype="u1"),prefix_u=h["uniforms"][:24],warm=warm,first16=sch["prefix"],balanced=sch["balanced"],
             init_order=sch["diagnostic"],prefix_tie=np.array(sch["tie"])[:24,4],focal=-1 if focal is None else focal,tickets=tickets,
             menus=opts,noise=menu_u,tie=tie_u,bals=bals,codes=codes,quote=quote,after=post,physical=ne,charged_branch=used)
    return int(focal is not None),ne,used
def main():
    OUT.mkdir();(OUT/"data").mkdir()
    inputs=[HERE/x for x in ("contract.json","MATH.md","trust_net.py","study.py","test_math.py")]+[V253/p for p in ("network.py","direct_policy.py","run_study.py","run1/independent_cells.pt")]+[parent.base.V250/p for p in ("program.py","world.py","run1/model.pt")]+[parent.V251/p for p in ("experiment.py","ancestor.py")]
    pins={str(p):sha(p) for p in inputs};n=TrustNet();torch.save(n.state_dict(),OUT/"frozen.pt")
    savejson(OUT/"start.json",dict(utc=utc(),pins=pins,checkpoint=sha(OUT/"frozen.pt"),head_names=POL,quote=["transfer_without_target","exact_target","v253_joint","local_transfer_trust","shared_transfer_trust","conditional_link_trust","policy_probability"]))
    start=time.perf_counter();inc=ne=charged=0;idx=[(a,k) for k in range(C["n_per_family"]) for a in range(len(F))]
    with ProcessPoolExecutor(max_workers=C["resource"]["workers"]) as pool:
        for j,(i,n,b) in enumerate(pool.map(one,idx,chunksize=3),1):
            inc+=i;ne+=n;charged+=b
            if j%224==0:print(f"{j}/{len(idx)} worlds; {time.perf_counter()-start:.1f}s",flush=True)
    assert charged==R*T*(8*inc+7*len(idx)) and ne<=charged+24*len(idx)
    assert all(sha(p)==v for p,v in pins.items())
    result=dict(worlds=len(idx),prefix_incidents=inc,actual_common=24*len(idx),actual_distinct_four_step_episodes=ne,actual_steps=4*ne,branches_charged_excluding_prefix=charged,
        paired_policy_trajectories=charged//T,charged_including_per_policy_common=charged//T*66,optimizer_steps=0,gradient_trained_parameters=0,elapsed_s=time.perf_counter()-start,end_utc=utc())
    savejson(OUT/"native.json",result);print(json.dumps(result),flush=True)
if __name__=="__main__":main()
