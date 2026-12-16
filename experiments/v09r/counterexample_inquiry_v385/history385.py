"""Only the older paid focus queries are discovery data; no trial or blind files."""
import gzip,json
import numpy as np
from inquiry385 import markers,MN
def concat(rows):
    return tuple(np.concatenate(x,axis=0) for x in zip(*rows))
def load_history(src,origins,value):
    h={k:[] for k in origins};n=json.loads((src.parent/'train_end.json').read_text())['waves']
    for j in range(n):
        d=src/f'{j:03}_practice';query={};keys=set()
        with np.load(d/'predictions_before_outcomes.npz') as p,np.load(d/'before.npz') as b,np.load(d/'early.npz') as e,np.load(d/'t2_issued.npz') as t2,np.load(d/'terminal.npz') as zz:
            for k in origins:
                t=k+'_';r=t+'focus_';s=p[r+'sel'];left=p[r+'exp_pre'][s];right=p[r+'exp_post'][s];ok=(left[:,2]<=left[:,0])&(right[:,2]<=right[:,0]);ss=s[ok];ix=p[t+'elig'][ss];a=p[r+'alt'][ss];y=zz[r+'y'][ok];x=p[t+'features'][ss];root=b['root'][ix];g=b['goal'][ix]
                base=[(int(l),int(i),int(u),-1) for l,i,u in zip(ix,e[t+'e'][ix],t2[t+'req2'][ix])]
                alt=[(*ky[:3],int(v)) for ky,v in zip(base,a)];keys.update(base);keys.update(alt);query[k]=x,a,y,root,g,base,alt
        native={}
        with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                l,e,u,v,z,path=json.loads(line);key=(l,e,u,v)
                if key in keys:native[key]=z,path
        for k,(x,a,y,root,g,base,alt) in query.items():
            yy=value(np.array([native[z][0] for z in base],int),np.array([native[z][0] for z in alt],int),g);assert np.array_equal(yy,y)
            m=np.array([markers(native[q][1],native[u][1]) for q,u in zip(base,alt)],np.bool_).reshape(-1,len(MN));h[k].append((x,a,y.astype(int),m,root))
    return {k:concat(v) for k,v in h.items()}
