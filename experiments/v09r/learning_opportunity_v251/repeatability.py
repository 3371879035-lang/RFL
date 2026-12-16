import gzip,json,csv
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
fam=json.loads((P/"contract.json").read_bytes())["families"]
raw={}
for f in fam:
    result=[]
    for path in sorted((P/"run1"/"captures").glob(f+"_*.json.gz")):
        with gzip.open(path,"rt",encoding="utf8") as z:world=json.load(z)
        with (P/"run1"/"decisions"/(path.name[:-8]+".json")).open(encoding="utf8") as z:d=json.load(z)
        on=d["focal"] is not None;ys=[]
        for r in world["reps"]:
            count=[sum(x%2 for x in b["learn"])+(b["root"]%2) for b in r["branches"]]
            ys.append(count[1]-count[0] if on else 0)
        x=np.mean(ys[::2]);y=np.mean(ys[1::2])
        result.append([int(on),d["decision"]["choices"]["learning"],x,y])
    raw[f]=np.array(result)
def metrics(array,indices):
    # [resamples,worlds,columns]
    x=array[indices];t,z,a,b=x[:,:,0],x[:,:,1],x[:,:,2],x[:,:,3]
    eligible=t.sum(1);prob=(z*t).sum(1)/eligible
    direct=z*(a+b)/2;hold=((a>0)*b+(b>0)*a)/2
    abar=(a*t).sum(1)/eligible;bbar=(b*t).sum(1)/eligible
    cv=(t*(a-abar[:,None])*(b-bbar[:,None])).sum(1)/(eligible-1)
    return dict(holdout_minus_ordinary=hold.mean(1),holdout_minus_learning=(hold-direct).mean(1),
                same_rate_advantage=((z-prob[:,None])*t*(a+b)/2).mean(1),
                within_family_covariance=cv,holdout_probe_rate=((a>0).mean(1)+(b>0).mean(1))/2)
def summary(point,boot):
    return dict(estimate=float(point),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)))
rng=np.random.default_rng(2517271);per={};bs={};pts={}
for f in fam:
    n=len(raw[f]);pts[f]=metrics(raw[f],np.arange(n)[None]);bs[f]=metrics(raw[f],rng.integers(n,size=(6000,n)))
    per[f]={k:summary(pts[f][k][0],bs[f][k]) for k in bs[f]}
per["all"]={k:summary(np.mean([pts[f][k][0] for f in fam]),np.mean([bs[f][k] for f in fam],axis=0)) for k in bs[fam[0]]}
with (P/"analysis1"/"repeatability.json").open("x",encoding="utf8") as z:json.dump(per,z,indent=2,allow_nan=False)
print(json.dumps(per["all"],indent=2))
