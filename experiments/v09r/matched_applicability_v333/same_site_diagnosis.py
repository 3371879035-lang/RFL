"""Stored-only diagnostic: common level vs difference of alternative effects."""
import gzip,json
from collections import Counter,defaultdict
import numpy as np
from read333 import O,q,A,P,CTX,POOL,PAIR,dmat,val
def main():
    freq=defaultdict(Counter);sums=defaultdict(lambda:defaultdict(Counter))
    perlife=[]
    for i in range(8):
        final={}
        for m in (CTX,POOL,PAIR):
            with np.load(O/f"{i}_{m}.npz") as a:final[m]=a["w"]
        with gzip.open(O/f"{i}.jsonl.gz","rt",encoding="utf8") as f:
            ev=[json.loads(s) for s in f]
        off={e["root"]:e for e in ev if e["event"]=="offer"}
        costs=defaultdict(lambda:defaultdict(Counter))
        for evr in ev:
            if evr["event"]!="outcomes" or not evr["common"] or not evr["Ys"]:continue
            r=evr["root"];x=off[r];ys=[evr["Ys"][str(j)] for j in (0,1)];z=evr["Z"]
            d=np.array([val(y,z) for y in ys]);target=int(max(d)>0);ph=evr["phase"]
            c=freq[ph];c["sites"]+=1;c["original_both"]+=z==3
            c["original_incomplete"]+=z!=3;c["any_gain"]+=target
            c["incomplete_neither_gains"]+=z!=3 and not target
            c["both_directions_zero"]+=bool((d==0).all())
            c["some_risk"]+=bool((d<0).any());c["both_risk"]+=bool((d<0).all())
            c["different_outcome_vectors"]+=ys[0]!=ys[1];c["different_signed_effects"]+=int(d[0]!=d[1])
            for m,ss in x["scores"].items():
                stages=[(ph+"_before",np.asarray(ss))]
                if ph=="train" and m in final:
                    stages.append(("train_fitted",np.clip(x["old"]+dmat(x,m!=POOL)@final[m],-1.,1.)))
                for st,s in stages:
                    err=s-d;level=float(err.mean())**2;contrast=float((err[0]-err[1])/2)**2
                    assert abs(level+contrast-float((err**2).mean()))<1.e-10
                    vals=dict(n=1,level=level,contrast=contrast,total=level+contrast,
                              mean_prediction=float(s.mean()),mean_outcome=float(d.mean()))
                    if d[0]!=d[1]:
                        vals["different"]=1;vals["ordered_right"]=int((s[0]-s[1])*(d[0]-d[1])>0)
                        vals["tied_forecast"]=int(s[0]==s[1])
                    if max(s)>1.e-12:
                        j=int(np.argmax(s))
                        vals.update(acted=1,acted_prediction=float(s[j]),acted_outcome=float(d[j]))
                    sums[st][m].update(vals);costs[st][m].update(vals)
        perlife.append(costs)
    summary={}
    for ph,arm in sums.items():
        summary[ph]={}
        for m,c in arm.items():
            h={k:c[k] for k in ("n","acted","different","ordered_right","tied_forecast")}
            for k in ("level","contrast","total","mean_prediction","mean_outcome"):h[k]=c[k]/c["n"]
            for k in ("acted_prediction","acted_outcome"):h[k]=c[k]/c["acted"] if c["acted"] else None
            summary[ph][m]=h
    q.save(O/"same_site_diagnosis.v2.json",dict(post_hoc=True,new_rollouts=0,new_parameter_updates=0,
        scope="Only same-site top-two offers; train_fitted explicitly in sample. Stored actual pair on each held site.",
        frequencies=freq,mean_errors=summary,by_life_raw=perlife))
    for m in (POOL,CTX):
        print(m,[(k,round(summary[k][m]["level"],5),round(summary[k][m]["contrast"],5),summary[k][m]["ordered_right"]) for k in ("train_fitted","held_before")])
    print("held",dict(freq["held"]))
if __name__=="__main__":main()
