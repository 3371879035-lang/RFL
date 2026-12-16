"""Trace-only check and a separate QR solution for the fitted calibration residuals."""
import sys,csv,json,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
HERE=Path(__file__).resolve().parent;P=HERE.parent;sys.path.insert(0,str(P))
from review336 import events,rd,save,mask,prefix,rel,stat,change,input_at
R=HERE/"run1";C=rd(HERE/"contract.json");ARMS=C["arms"];policy=("closed","veto","alt","raw","direct","bias","scores","conditional")
def feat(d,a,j,scale,kind):
    if kind=="bias":return np.ones(1)
    h=np.tanh(np.array([d[j-1],d[2]*(-1 if j==1 else 1)])/scale)
    return np.r_[1.,h,int(a==j),int(a==0)] if kind=="conditional" else np.r_[1.,h]
def check_fit(i):
    data=rd(R/f"{i}_fit.json");rows=data["practice"];saved=data["calibrators"]
    bought=set();answers={};n=0
    for q in events(P/"run1"/f"{i}.jsonl.gz"):
        if q["event"]=="request":bought.update(q["bought"]["active"])
        if q["event"]=="answer" and "active" in q["buyers"]:answers[q["root"]]=(q["k"],q["KON"])
        if q["event"]=="update" and q["k"]==8:break
    assert len(rows)==len(bought)==48 and {q["root"] for q in rows}==bought
    assert all((q["batch"],q["ys"])==answers[q["root"]] for q in rows)
    for kind in ("bias","scores","conditional"):
        for j in (1,2):
            d=np.array([q["d"] for q in rows]);scale=np.sqrt((d[:,[j-1,2]]**2).mean(0));scale=np.where(scale>0,scale,1)
            z=saved[kind];assert np.allclose(scale,z["scale"][str(j)])
            H=np.array([feat(q["d"],q["raw"],j,scale,kind) for q in rows])
            y=np.array([rel(q["ys"][j],q["ys"][0])-q["d"][j-1] for q in rows]);dim=H.shape[1]
            w=np.linalg.lstsq(np.vstack([H,2*np.eye(dim)]),np.r_[y,np.zeros(dim)],rcond=None)[0]
            assert np.allclose(w,z["w"][str(j)],atol=1.e-10)
    return saved
def process(i):
    fit=check_fit(i);paths={};choices={};count=Counter()
    for j,q in enumerate(events(R/f"{i}.jsonl.gz")):
        assert q["seq"]==j;ev=q["event"];ph,r,tag,m=q.get("phase"),q.get("root"),q.get("tag"),q.get("arm")
        if ev=="origin":org=q
        elif ev=="path":
            tr=q["trace"];assert 0<len(tr)<=14 and mask(tr)==q["Z"] and not q["charged"]
            key=ph,r,m,tag;assert key not in paths;paths[key]=q;count.update(episodes=1,steps=len(tr))
        elif ev=="choose":
            choices[ph,r,m,tag]=q["site"]
        elif ev=="retain":ver=q["verdict"]
    assert count==rd(R/f"{i}.json")["counts"]
    held=defaultdict(Counter);details=defaultdict(Counter);pair=defaultdict(Counter);cuts=defaultdict(Counter);groups=defaultdict(list);blind=defaultdict(Counter);cases=[];N=0
    for phase,rs in org["banks"].items():
        for r in rs:
            ms=["conditional","incumbent"] if phase=="panel" else [*ARMS,"installed"]
            rows={m:paths[phase,r,m,"installed" if m=="installed" else "policy"] for m in ms}
            if phase=="panel":continue
            y={m:a["Z"] for m,a in rows.items()};K,O,T=y["veto"],y["closed"],y["alt"];answers=(K,O,T)
            assert rows["installed"]["trace"]==rows["conditional" if ver["role"]=="draft" else "incumbent"]["trace"]
            for m,z in y.items():stat(held[m],z)
            for m in ("raw","direct","bias","scores","veto","base","incumbent"):change(pair[m+"->conditional"],y[m],y["conditional"])
            ss={m:choices[phase,r,m,"policy"] for m in policy};s=ss["raw"]
            if not s:
                assert all(a is None and rows[m]["trace"]==rows["closed"]["trace"] for m,a in ss.items());continue
            t=s["t"];acts=s["actions"];j=s["d"];N+=1
            prefix(rows["veto"],rows["closed"],t,acts[1]);prefix(rows["veto"],rows["alt"],t,acts[2])
            assert input_at(rows["veto"]["trace"],t)==s["x"]
            d=s["scores"][:3];x,b,c=d;raw=max((1,0,2),key=lambda a:(-x-b,x-c,b+c)[a]);assert raw==j
            for m,z in ss.items():
                ch=z["d"];sel=answers[ch];cc=details[m];mode=org["modes"][str(r)]
                assert z["actions"]==acts and z["x"]==s["x"] and z["t"]==t
                assert rows[m]["trace"]==rows[("veto","closed","alt")[ch]]["trace"]
                groups[m,mode,*acts[:2]].append((K,O,T,ch))
                good=rel(O,K)>0;bad=rel(O,K)<0
                cc.update(sites=1,old_good=int(good),old_bad=int(bad),save_bad=int(bad and not K&~sel),spoil_good=int(good and bool(O&~sel)),
                          rescued_both=int(K!=3 and sel==3),lost_both=int(K==3 and sel!=3),both=int(sel==3))
                cc["KON"[ch]]+=1
                if m not in ("raw","direct","bias","scores","conditional"):continue
                adj=[0.,d[0],d[1]]
                if m not in ("raw","direct"):
                    for a in (1,2):adj[a]+=feat(d,raw,a,fit[m]["scale"][str(a)],m)@fit[m]["w"][str(a)]
                assert ch==(raw if m=="raw" else max((1,0,2),key=lambda a:adj[a])) and np.allclose(z["scores"],[*d,*adj[1:]])
                for a in (1,2):
                    cc["all_target_sq"]+=(rel(answers[a],K)-adj[a])**2;cc["all_predictions"]+=1
                    cc["all_signed_sum"]+=rel(answers[a],K);cc["all_pred_sum"]+=adj[a]
                if ch:
                    cc["selected_actual_sum"]+=rel(sel,K);cc["selected_predict_sum"]+=adj[ch];cc["selected_n"]+=1
                if j!=ch:
                    kind="reactivated" if j==0 else "to_original" if ch==0 else "switch"
                    change(cuts[m+"/"+kind],answers[j],sel)
            cases.append(dict(source=i,root=r,clock=org["modes"][str(r)],t=t,K=K,O=O,N=T,raw="KON"[raw],direct="KON"[ss["direct"]["d"]],
                              bias="KON"[ss["bias"]["d"]],scores="KON"[ss["scores"]["d"]],conditional="KON"[ss["conditional"]["d"]]))
    for (m,*_),vals in groups.items():
        rates=np.bincount([v[-1] for v in vals],minlength=3)/len(vals);b=blind[m]
        for k,o,n,_ in vals:
            ys=(k,o,n);b["both"]+=sum(p*(y==3) for p,y in zip(rates,ys))
    ref=[paths["panel",r,"incumbent","policy"]["Z"] for r in org["banks"]["panel"]];pro=[paths["panel",r,"conditional","policy"]["Z"] for r in org["banks"]["panel"]]
    assert ver["profiles"]=={"current":ref,"draft":pro} and ver["role"]==("draft" if ref!=pro and all(a&b==a for a,b in zip(ref,pro)) else "current")
    return dict(source=i,opened=N,counts=count,held=held,details=details,paired=pair,changes=cuts,blind=blind,kept=ver["role"]),cases
def main():
    ex=rd(R/"exit.json");assert ex["complete"]
    for p,h in rd(R/"start.json")["inputs"].items():
        with (P.parents[2]/p).open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==h
    rows=[];cases=[];out={}
    for i in C["sources"]:
        q,ss=process(i);rows.append(q);cases+=ss
    for f in ("held","details","paired","changes","blind"):
        counter=defaultdict(Counter)
        for q in rows:
            for k,src in q[f].items():counter[k].update(src)
        out[f]=counter
    assert all(sum(q["counts"][k] for q in rows)==v for k,v in ex["counts"].items())
    out["opened"]=len(cases);out["counts"]=ex["counts"];out["installed_sources"]=[q["source"] for q in rows if q["kept"]=="draft"]
    save(R/"results.json",dict(summary=out,lives=rows))
    with (R/"paired_sites.csv").open("x",encoding="utf-8-sig",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(cases[0]));wr.writeheader();wr.writerows(cases)
    print(json.dumps(dict(counts=out["counts"],opened=len(cases),held=out["held"],adopted=out["installed_sources"])))
if __name__=="__main__":main()
