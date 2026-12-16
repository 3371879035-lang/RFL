"""A second actual executor, with disjoint public configurations and unobserved states."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import gzip,hashlib,json,random,sys,time
from relations import C,ARMS,V262,Policy,run
HERE=Path(__file__).resolve().parent
EXT=HERE.parent/"evidence_to_revision_v255"
sys.path.insert(0,str(EXT))
from relay import Relay
K=C["relay"];D=K["bits"];N=1<<D
TERMS=tuple((i,-1) for i in range(D));FEATURES=tuple((i,-1,1) for i in range(D))

def bits(x):return [(x>>i)&1 for i in range(D)]

class World:
    def __init__(self,seed,name):
        self.seed=seed;self.name=name
        self.used=random.Random(seed^0x285979).sample(range(D),4)
        def effect(x,u):
            a,b,c,e=[bits(x)[k] for k in self.used]
            if name=="ternary":
                return -1 if (a^b) and c else 0 if (not c) and e else 2
            t={"single":a,"selector":b if a else c,"parity":a^b^c,"latent":a^u}[name]
            return -t
        self.env=Relay([0]*(2*N),[effect(x,u)%5 for x in range(N) for u in range(2)])
    def raw(self,x,phase,move,u=None):
        goal=(self.seed+17*x+phase)%5
        if u is None:u=random.Random((self.seed<<17)^(phase<<7)^x).randrange(2)
        return [self.env.deliver(2*x+u,goal,i,(0,move)).row() for i in range(3)]
    def pair(self,id,x,phase,u=None):
        a,b=[self.raw(x,phase,m,u) for m in (0,1)]
        d=[int(v[4]==v[3])-int(w[4]==w[3]) for w,v in zip(a,b)]
        w=0 if -1 in d else 2 if 1 in d else 1
        return dict(id=id,atoms=bits(x),y=w,delta=d),dict(x=x,phase=phase,id=id,u=u,raw=[a,b])

def case(seed,kind):
    indices=list(range(1,N-1));random.Random(seed^0xE2394).shuffle(indices)
    warm=[0,N-1]+indices[:K["warm"]-2];start=K["warm"]-2
    t=start+K["pool"];v=t+K["test"]
    train=indices[start:t];test=indices[t:v];held=indices[v:];assert len(held)==K["held"]
    w=World(seed,kind);past=[];observed=[]
    for j,x in enumerate(warm):
        f,p=w.pair(f"warm/{x:03}",x,21+j);past.append(f);observed.append(p)
    menu=[dict(id=f"try/{x:03}",atoms=bits(x)) for x in train]
    where={p["id"]:x for p,x in zip(menu,train)}
    actual={};methods={};actors={"A":Policy(None)}
    for m in ARMS:
        actual[m]=[]
        def perform(id):
            f,p=w.pair(id,where[id],51);actual[m].append(p);return f
        y=methods["growth"]["journal"] if m=="relations_yoked" else None
        methods[m],_,_=run(past,menu,TERMS,FEATURES,{},perform,K["query"],m,y)
        actors[m]=Policy(methods[m]["proposal"])
    def panel(positions,phase):
        return [dict(x=x,u=u,results={m:w.raw(x,phase,int(a.at(bits(x))),u) for m,a in actors.items()})
                for x,u in positions]
    val=panel([(x,None) for x in test],71);keep={}
    for m in ARMS:
        evidence=[int(b[4]==b[3])-int(a[4]==a[3]) for r in val for a,b in zip(r["results"]["A"],r["results"][m])]
        keep[m]=methods[m]["proposal"] is not None and 1 in evidence and -1 not in evidence
        actors[m+"_kept"]=actors[m] if keep[m] else actors["A"]
    targets=[(x,u) for x in held for u in ((0,1) if kind=="latent" else (None,))]
    final=panel(targets,91)
    receive=[]
    for x,u in targets:
        f,p=w.pair(f"held/{x:03}/{u}",x,91,u)
        receive.append(dict(fact=f,proof=p,scope={m:actors[m].at(f["atoms"]) for m in ARMS}))
    return dict(seed=seed,family=kind,layout=dict(warm=warm,practice=train,validation=test,held=held),
        features=FEATURES,past=past,past_raw=observed,menu=menu,actual=actual,methods=methods,
        validation=val,held=final,kept=keep,marginal=receive,
        external=dict(directions=w.used,invocations=w.env.events,stages=w.env.ticks))

def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def put(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,indent=2,allow_nan=False)

def main():
    out=HERE/"relay_run1";out.mkdir()
    files=[HERE/k for k in ("MODEL.md","contract.json","relations.py","relay_exp.py","test_relations.py")]
    files += [V262/n for n in ("learner.py","executor.py","contract.json")]
    files += [EXT/n for n in ("relay.py","mechanism.py")]+[HERE.parent/"factor_trial_v250"/"program.py"]
    pins={str(p):sha(p) for p in files};start=time.perf_counter();tot=Counter()
    put(out/"start.json",dict(utc=datetime.now(timezone.utc).isoformat(),inputs=pins))
    try:
        with gzip.open(out/"cases.jsonl.gz","xt",encoding="utf8",compresslevel=3) as f:
            for j in range(K["base_seeds"]):
                for name in K["families"]:
                    z=case(K["seed_start"]+j,name);u=z["external"]
                    tot.update(cases=1,invocations=u["invocations"],stages=u["stages"])
                    assert tot["invocations"]<=K["request_budget"]
                    f.write(json.dumps(z,separators=(",",":"),allow_nan=False)+"\n")
                if (j+1)%8==0:print(j+1,"base configurations",time.perf_counter()-start,flush=True)
        assert all(sha(p)==h for p,h in pins.items())
        result=dict(exit=0,counts=tot,optimizer_steps=0,inputs=len(pins),seconds=time.perf_counter()-start)
        put(out/"native.json",result);print(json.dumps(result),flush=True)
    except BaseException as e:
        put(out/"error.json",dict(exit=1,error=repr(e),partial=tot));raise
if __name__=="__main__":main()
