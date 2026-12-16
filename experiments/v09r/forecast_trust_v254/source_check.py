"""Post-result decomposition, *not* a new trial. Distinguish direct successes from untried alternatives."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
import csv,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from readout import P,D,F,S,choose
O=P/"source_check1"
def one(path):
    with np.load(path) as z:
        fi=int(z["fi"]);common=z["common"];c=z["codes"];menus=z["menus"];q=z["quote"];tie=z["tie"];p=z["prob"];w=int(z["world"])
    n0=np.bincount(common>>1,minlength=16)
    rows=[]
    for r,reg in enumerate(S):
        if c[r,0,0,0]==255:continue
        for j,name in ((0,"ordinary"),(2,"direct"),(4,"score_local")):
            codes=c[r,:,j,:18];ac=codes>>1;menu=menus[r,:,:18];fs=q[r,:,j,:18];tt=tie[r,:,:18]
            n=n0+np.cumsum(ac[...,None]==np.arange(16),axis=1)-(ac[...,None]==np.arange(16))
            direct=choose(fs[...,1],tt,menu);joint=choose(fs[...,2],tt,menu)
            fixed=choose((fs[...,1]+fs[...,0])/2,tt,menu);local=choose(fs[...,1]+fs[...,3]*(fs[...,0]-fs[...,1]),tt,menu)
            pick=lambda v,a:np.take_along_axis(v,a[...,None],axis=-1)[...,0]
            ni=pick(n,direct);nj=pick(n,joint);same=direct==joint;diff=p[direct]-p[joint];pos=diff>1e-14;neg=diff< -1e-14
            jm=np.take_along_axis(fs[...,1],np.argmax(menu==joint[...,None],axis=-1)[...,None],axis=-1)[...,0]
            if j==0:assert np.array_equal(joint,ac)
            if j==2:assert np.array_equal(direct,ac)
            if j==4:assert np.array_equal(local,ac)
            metrics=dict(d_new=ni==0,actual_new=pick(n,ac)==0,d_j_disagree=~same,d_j_better=pos,d_j_worse=neg,
                         better_new=pos&(ni==0),better_seen=pos&(ni>0),better_new_over_seenbelowhalf=pos&(ni==0)&(nj>0)&(jm<.5),
                         better_seen_over_new=pos&(ni>0)&(nj==0),equal_changed=(~same)&~pos&~neg,
                         net_gain_if_new=diff*(ni==0),net_gain_if_seen=diff*(ni>0),local_vs_fixed_change=local!=fixed,
                         local_vs_fixed_substantive=(local!=fixed)&(np.abs(p[local]-p[fixed])>1e-14))
            for horizon in (1,18):
                rows.append(dict(family=F[fi],world=w,stream=reg,path=name,horizon=horizon,**{k:float(v[:,:horizon].mean()) for k,v in metrics.items()}))
    return rows
def main():
    O.mkdir();rows=[]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for v in pool.map(one,sorted((D/"data").glob("*.npz")),chunksize=8):rows.extend(v)
    with (O/"world.csv").open("x",encoding="utf8",newline="") as z:
        out=csv.DictWriter(z,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    metrics=list(rows[0])[5:];out={}
    for s in S:
        out[s]={}
        for n,fs in {"original5":F[:5],**{f:[f] for f in F}}.items():
            k={}
            for name in ("ordinary","direct","score_local"):
                k[name]={}
                for h in (1,18):
                    v=[]
                    for ff in fs:
                        ss=[r for r in rows if (r["stream"],r["family"],r["path"],r["horizon"])==(s,ff,name,h)]
                        v.append(np.mean([[r[metric] for metric in metrics] for r in ss],axis=0))
                    k[name][h]=dict(zip(metrics,np.mean(v,axis=0)))
            out[s][n]=k
    with (O/"summary.json").open("x",encoding="utf8") as z:json.dump(out,z,indent=2,allow_nan=False)
    print("post-result diagnostic only,",len(rows),"world/path/horizon rows; new actual trials: 0")
if __name__=="__main__":main()
