"""Genuine multi-background sibling experimentation and whole actor practice."""
import os
for n in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[n]="1"
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime,timezone
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
import gzip,hashlib,json,sys,time
from transport import C,ARMS,V264,packet_catalogue,initial,forecast,run
S=spec_from_file_location("pursuit_v264_for_matched_practice",V264/"chase.py")
E=module_from_spec(S);S.loader.exec_module(E)
P=E.P;L=E.L;F=E.F;W=E.W
HERE=Path(__file__).resolve().parent;OUT=HERE/"run1";H=C["horizon"]

def old_path(i):return V264/"run1/data"/f"{26431000+i}.json.gz"
def dlt(a,b):return [int(v)-int(u) for u,v in zip(a["req"],b["req"])]
def fact(q):return {k:q[k] for k in ("id","atoms","delta","y")}

def case(i):
    old=F.saved(old_path(i));seed=C["seed_start"]+i
    out=dict(seed=seed,archive=old["seed"],eligible=old["eligible"])
    if not old["eligible"]:return out
    if F.BANK is None:F.BANK=W.P.W.MapBank(W.P.MAPS);E.setup(W.P.W.DIR)
    base,memo=L.load_parent(i);scope=tuple(old["scope"]);macro=tuple(old["macro"])
    assert base.identity==old["source"] and next(tuple(r["program"]) for r in memo if tuple(r["ctx"])==scope)==macro
    prior=old["warm"]+[r["fact"] for r in old["methods"]["wide_active"]["journal"]]
    train,bank=E.explore(seed,base,scope,macro,"train",C["training"])
    cards=packet_catalogue(train["exposures"]);menu=[q for _,q in bank.values()]
    roots={**old["train"]["root"],**train["root"]}
    def direct(catalogue,c):
        raw=[P.probed(t,catalogue) for t in c["ids"]]
        return dict(packet=c,facts=list(map(fact,raw)),physical=raw)
    warm=[direct(bank,c) for c in initial(cards,C["warm_packets"])]
    models={};runbook={};methods={};receipts={};actors={"A":E.Actor(base,scope,macro,None)}
    for m in ARMS:
        receipts[m]=[]
        def receive(k):
            q=P.probed(k,bank);receipts[m].append(q)
            return fact(q)
        y=methods["joint_active"]["journal"] if m=="relative_yoked" else None
        methods[m],runbook[m],models[m]=run(prior,warm,menu,cards,roots,receive,m,y)
        actors[m]=E.Actor(base,scope,macro,methods[m]["proposal"])
    def ordinary(phase,plan,hold=False):
        start,n=C[plan];rows=[]
        for e in range(n):
            k=start+e*(2 if hold else 1);o=F.fresh(seed,phase,k)
            rows.append(dict(ticket=k,map=int(o[0].map_id),results={m:E.whole(o,a,H) for m,a in actors.items()}))
        return rows
    def focus(capture,options):
        rows=[];all_=defaultdict(list)
        for k,p in capture["root"].items():all_[p].append(k)
        for p,keys in sorted(all_.items()):
            keys=sorted(keys);k=keys[int(p)%len(keys)]
            trial,_=options[k];a=trial.a;source=(a.w,a.o,a.recent,a.last)
            rows.append(dict(ticket=k,parent=p,at=trial.at,earlier=trial.already,map=int(a.w.map_id),
                results={m:E.whole(source,g,H-trial.at,trial.already) for m,g in actors.items()}))
        return rows
    vc,vbank=E.explore(seed,base,scope,macro,"train",C["validation"])
    validation=dict(ordinary=ordinary("train","ordinary_validation"),focal=focus(vc,vbank));keep={}
    for m in ARMS:
        signs=[v for k in validation.values() for q in k for v in dlt(q["results"]["A"],q["results"][m])]
        keep[m]=methods[m]["proposal"] is not None and 1 in signs and -1 not in signs
        actors[m+"_kept"]=actors[m] if keep[m] else actors["A"]
    hc,hbank=E.explore(seed,base,scope,macro,"v265-hold-focal",C["focal_held"],held=True)
    held=dict(ordinary=ordinary("v265-hold-natural","ordinary_held",True),focal=focus(hc,hbank));challenge=[]
    for c in initial(packet_catalogue(hc["exposures"]),C["held_challenges"]):
        atoms=[hbank[q][1]["atoms"] for q in c["ids"]]
        preds={m:forecast(runbook[m],models[m],atoms) for m in ARMS}
        challenge.append(dict(prediction=preds,actual=direct(hbank,c),
                              proposals={m:[actors[m].net.at(x) for x in atoms] for m in ARMS}))
    return dict(**out,source=base.identity,scope=scope,rep=base.rep,macro=macro,prior=prior,
        train=train,menu=menu,cards=cards,warm=warm,methods=methods,receipts=receipts,validation_capture=vc,
        validation=validation,kept=keep,held_capture=hc,held=held,challenge=challenge,
        actor_id={m:g.identity for m,g in actors.items()})

def cost(z):
    r=Counter(cases=1,eligible=int(z["eligible"]))
    if not z["eligible"]:return r
    for k in ("train","validation_capture","held_capture"):
        c=z[k]
        r.update({k+"_prefix_steps":sum(len(n["trace"]) for n in c["prefix"]),
                  k+"_prelude_steps":sum(n["step"] is not None for n in c["exposures"]),
                  k+"_inventory":len(c["root"])})
    r.update(options=len(z["cards"]),old_actual_facts=len(z["prior"]))
    for k,groups in (("warm",z["warm"]),("challenge",[v["actual"] for v in z["challenge"]])):
        ran=[q for g in groups for q in g["physical"]]
        r.update({k+"_packets":len(groups),k+"_steps":sum(v["physical"] for v in ran)})
    for m,rows in z["receipts"].items():
        r.update({m+"_pairs":len(rows),m+"_steps":sum(v["physical"] for v in rows)})
    for name in ("validation","held"):
        for where,pack in z[name].items():
            rows=[q for g in pack for q in g["results"].values()]
            r.update({name+"_"+where+"_runs":len(rows),name+"_"+where+"_steps":sum(q["steps"] for q in rows)})
    return r

def sha(p):
    with Path(p).open("rb") as x:return hashlib.file_digest(x,"sha256").hexdigest()
def put(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,indent=2,allow_nan=False)
def work(i):
    z=case(i)
    with gzip.open(OUT/"data"/f'{z["seed"]}.json.gz',"xt",encoding="utf8",compresslevel=3) as f:
        json.dump(z,f,separators=(",",":"),allow_nan=False)
    return cost(z)
def main():
    OUT.mkdir();(OUT/"data").mkdir()
    pins=json.loads((V264/"run1/start.json").read_bytes())["inputs"]
    assert all(sha(f)==v for f,v in pins.items())
    a=[HERE/n for n in ("MODEL.md","contract.json","experiment.py","transport.py","test_transport.py")]
    pins={**pins,**{str(f):sha(f) for f in a+[old_path(i) for i in range(C["n"])]}}
    put(OUT/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins))
    tac=time.perf_counter();summary=Counter()
    try:
        with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
            for j,r in enumerate(pool.map(work,range(C["n"]),chunksize=1),1):
                summary.update(r)
                if j%8==0:print(j,"real matched clusters",time.perf_counter()-tac,flush=True)
        s=sum(v for k,v in summary.items() if k.endswith("_steps"))
        assert s<=C["max_steps"] and all(sha(f)==v for f,v in pins.items())
        result=dict(exit=0,counts=summary,steps=s,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-tac)
        put(OUT/"native.json",result);print(json.dumps(result),flush=True)
    except BaseException as e:
        put(OUT/"error.json",dict(exit=1,error=repr(e),partial=summary));raise
if __name__=="__main__":main()
