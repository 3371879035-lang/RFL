"""Genuine external requests with explicit visible scope and hidden task law."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,random,sys,time
from learner import C,ARMS,label,run
from executor import ScopeNet
HERE=Path(__file__).resolve().parent
EXT=HERE.parent/"evidence_to_revision_v255"
sys.path.insert(0,str(EXT))
from relay import Relay
K=C["relay"]
X=1<<K["dimensions"]
TERMS=tuple((i,-1) for i in range(K["dimensions"]))
A,Q=(0,0),(0,1)

def visible(x):
    return [(x>>j)&1 for j in range(K["dimensions"])]

class Service:
    def __init__(self,seed,name):
        self.seed=seed;self.name=name
        self.features=random.Random(seed^0x51A19B).sample(range(K["dimensions"]),3)
        i,j,k=self.features
        table=[]
        for x in range(X):
            a,b,c=[visible(x)[r] for r in (i,j,k)]
            for context in (0,1):
                h={"single":a,"selector":b if a else c,"parity":a^b^c,"latent":a^context}[name]
                table.append((-h)%5)
        self.env=Relay([0]*(2*X),table)
    def setting(self,x,phase,context=None):
        goal=(self.seed+13*x+phase)%5
        if context is None:context=random.Random((self.seed<<14)^(phase<<7)^x).randrange(2)
        return 2*x+context,goal
    def whole(self,x,phase,policy,context=None):
        # Actor reads x before an external request; the latent bit is never offered to it.
        move=Q if policy(visible(x)) else A
        private,goal=self.setting(x,phase,context)
        return [self.env.deliver(private,goal,scope,move).row() for scope in range(3)]
    def compare(self,id,x,phase,context=None):
        raw=[self.whole(x,phase,lambda o:b,context) for b in (False,True)]
        a,b=raw;g=a[0][3]
        d=[int(q[4]==g)-int(p[4]==g) for p,q in zip(a,b)]
        return dict(id=id,atoms=visible(x),delta=d,y=label(d)),dict(ticket=id,x=x,phase=phase,raw=raw)

def study(seed,fam):
    numbers=list(range(1,X-1));random.Random(seed^0x263C00).shuffle(numbers)
    warm=[0,X-1,*numbers[:K["warm"]-2]]
    cut=K["warm"]-2
    train=numbers[cut:cut+K["practice_pool"]];cut+=K["practice_pool"]
    validation=numbers[cut:cut+K["validation"]];cut+=K["validation"]
    held=numbers[cut:]
    assert len(held)==K["held"]
    s=Service(seed,fam)
    old=[];warm_raw=[]
    for n,x in enumerate(warm):
        f,raw=s.compare(f"warm/{x:03}",x,21+n);old.append(f);warm_raw.append(raw)
    menu=[dict(id=f"practice/{x:03}",atoms=visible(x)) for x in train]
    legal={q["id"]:x for q,x in zip(menu,train)}
    actual={};specs={};banks={};actions={"A":ScopeNet(None)}
    for m in ARMS:
        actual[m]=[]
        def perform(ticket):
            f,r=s.compare(ticket,legal[ticket],51);actual[m].append(r);return f
        y=specs["literal_active"]["journal"] if m=="growth_yoked" else None
        specs[m],banks[m]=run(old,menu,TERMS,perform,C["practice"]["relay_pairs"],m!="literal_active",y)
        actions[m]=ScopeNet(specs[m]["proposal"])
    def execute(conditions,phase):
        return [dict(x=x,context=setting,results={m:s.whole(x,phase,a.at,setting) for m,a in actions.items()})
                for x,setting in conditions]
    val=execute([(x,None) for x in validation],71)
    kept={}
    for m in ARMS:
        diffs=[int(b[4]==a[3])-int(a[4]==a[3]) for w in val for a,b in zip(w["results"]["A"],w["results"][m])]
        kept[m]=specs[m]["proposal"] is not None and 1 in diffs and -1 not in diffs
        actions[m+"_kept"]=actions[m] if kept[m] else actions["A"]
    bins=(0,1) if fam=="latent" else (None,)
    field=[(x,setting) for x in held for setting in bins]
    readout=execute(field,91)
    forecasts=[];belief={m:banks[m].view() for m in ARMS}
    for x,context in field:
        pred={m:banks[m].forecast(visible(x),belief[m]) for m in ARMS}
        f,p=s.compare(f"held/{x:03}/{context}",x,91,context)
        forecasts.append(dict(prediction=pred,fact=f,practice=p,applies={m:actions[m].at(visible(x)) for m in ARMS}))
    return dict(seed=seed,family=fam,domain=dict(warm=warm,practice=train,validation=validation,held=held),
                past=old,menu=menu,warm_raw=warm_raw,actual=actual,methods=specs,validation=val,kept=kept,
                held=readout,marginal=forecasts,
                external=dict(features=s.features,invocations=s.env.events,stages=s.env.ticks))

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def obj(p,d):
    with p.open("x",encoding="utf8") as f:json.dump(d,f,indent=2,allow_nan=False)

def main():
    out=HERE/"relay_run1";out.mkdir()
    paths=[HERE/k for k in ("MODEL.md","contract.json","learner.py","executor.py","relay_exp.py","test_revision.py")]
    paths += [EXT/n for n in ("relay.py","mechanism.py")]+[HERE.parent/"factor_trial_v250"/"program.py"]
    pins={str(p):sha(p) for p in paths};t=time.perf_counter()
    obj(out/"start.json",dict(start=datetime.now(timezone.utc).isoformat(),input_sha=pins))
    tally=Counter()
    try:
        with gzip.open(out/"cases.jsonl.gz","xt",encoding="utf8",compresslevel=3) as f:
            for i in range(K["base_seeds"]):
                for fam in K["families"]:
                    z=study(K["seed_start"]+i,fam)
                    tally.update(cases=1,invocations=z["external"]["invocations"],stages=z["external"]["stages"])
                    f.write(json.dumps(z,separators=(",",":"),allow_nan=False)+"\n")
                    assert tally["invocations"]<=K["cap_invocations"]
                if (i+1)%8==0:print(f"{i+1} real base situations in {time.perf_counter()-t:.1f}s",flush=True)
        assert all(sha(Path(p))==v for p,v in pins.items())
        done=dict(exit=0,counts=tally,optimizer_steps=0,seconds=time.perf_counter()-t,input_files=len(pins))
        obj(out/"native.json",done);print(json.dumps(done),flush=True)
    except BaseException as e:
        obj(out/"error.json",dict(exit=1,detail=repr(e),finished=tally));raise
if __name__=="__main__":main()
