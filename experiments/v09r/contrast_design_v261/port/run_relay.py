"""Generate legally editable experiments from two actual opposite receipts."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
from itertools import combinations
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,json,random,sys,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE=ROOT.parent/"evidence_to_revision_v255"
sys.path[:0]=[str(ROOT),str(SOURCE)]
from design import METHODS,evaluate,inquiry,label
from relay import Relay
C=json.loads((HERE/"contract.json").read_bytes())
TERMS=tuple((i,-1) for i in range(4))
A,Q=(0,0),(0,1)

def atoms(x):return [(x>>i)&1 for i in range(4)]+[0]*6

class Service:
    def __init__(self,seed,world):
        self.driver,self.partner,self.other,self.unused=random.Random(seed).sample(range(4),4)
        self.world=world
        fields=(self.driver,self.partner,self.other) if world=="out_of_language" else (self.driver,)
        self.relay=Relay([0]*16,[-(sum(atoms(x)[j] for j in fields)%2)%5 for x in range(16)])
        self.permissions=Counter()
    def authorized(self,x,tier):
        self.permissions[tier]+=1
        b=atoms(x)
        return self.world!="locked" or tier=="unlock" or b[self.driver]==b[self.partner]
    def run(self,x,goal,commands,tier):
        # Access control belongs to this external service, not to inquiry.
        assert self.authorized(x,tier)
        return [self.relay.deliver(x,goal,k,commands).row() for k in range(3)]
    def compare(self,id,x,goal,tier):
        left=self.run(x,goal,A,tier);right=self.run(x,goal,Q,tier)
        delta=[int(b[4]==goal)-int(a[4]==goal) for a,b in zip(left,right)]
        return dict(id=id,x=x,atoms=atoms(x),y=label(delta),delta=delta,raw=dict(A=left,Q=right))
    def seal(self):
        return dict(driver=self.driver,partner=self.partner,third=self.other,requests=self.relay.events,
                    stages=self.relay.ticks,authorizations=dict(self.permissions))

def recipes(history,authority,tier,namespace):
    h=next(q for q in history if q["y"]==0);p=next(q for q in history if q["y"]==2)
    left=h["atoms"];right=p["atoms"]
    changes=[i for i in range(4) if left[i]!=right[i]]
    out=[]
    for k in range(1,len(changes)):
        for cols in combinations(changes,k):
            a=[right[i] if i in cols else left[i] for i in range(4)]
            x=sum(b<<i for i,b in enumerate(a))
            ok=authority(x,tier)
            out.append(dict(id=f"{namespace}/{x}",x=x,atoms=atoms(x),sources=[h["id"],p["id"]],
                            copy=list(cols),authorized=ok))
    return out

def search(service,past,register,kind,goal_offset,tier,waves):
    options={p["id"]:p for p in register if p["authorized"]}
    def perform(k):
        x=options[k]["x"]
        return service.compare(k,x,(goal_offset+x)%5,tier)
    # The learner sees only public request fields of authorized experiments.
    pool=[dict(id=p["id"],atoms=p["atoms"]) for p in options.values()]
    result,_=inquiry(kind,past,pool,perform,waves=waves,quota=3,terms=TERMS)
    return result

def arm_commands(p,x):
    return Q if p is not None and all(evaluate(h[:4],atoms(x))==p["branch"] for h in p["aliases"]) else A

def whole(service, proposals, tier, seed, prefix, count=None):
    """Whole scripts chosen once; execute exact candidate before promotion."""
    domain=[x for x in range(16) if service.authorized(x,tier)]
    panel=domain if count is None else sorted(random.Random(seed).sample(domain,count))
    rows=[]
    for x in panel:
        q=(seed+3*x)%5
        result={name:service.run(x,q,arm_commands(p,x),tier) for name,p in proposals.items()}
        rows.append(dict(x=x,goal=q,raw=result))
    return dict(phase=prefix,allowed_domain=domain,rows=rows)

def gates(panel,proposals):
    out={}
    for m,h in proposals.items():
        if m=="A":continue
        signs=[int(b[4]==r["goal"])-int(a[4]==r["goal"]) for r in panel["rows"]
               for a,b in zip(r["raw"]["A"],r["raw"][m])]
        out[m]=h is not None and 1 in signs and -1 not in signs
    return out

def panel(service,proposals,seed,tier):
    validation=whole(service,proposals,tier,seed+1301,"validation",count=4)
    kept=gates(validation,proposals)
    # Observation-only stage: pay for proposals and actually retained whole actors.
    signed={**proposals,**{m+"_kept":proposals[m] if ok else None for m,ok in kept.items()}}
    held=whole(service,signed,tier,seed+7809,"held")
    # Expose actual exact paired facts on the legal domain; this is never fed back.
    contrasts=[service.compare(f"held/{tier}/{r['x']}",r["x"],(seed+4407+r["x"])%5,tier)
               for r in held["rows"]]
    return dict(validation=validation,kept=kept,held=held,held_pairs=contrasts)

def one(seed,world):
    s=Service(seed,world)
    old=[s.compare(f"old/{i}",x,(seed+i)%5,"original") for i,x in enumerate((0,15,0,15))]
    requests=recipes(old,s.authorized,"original","request")
    methods={m:search(s,old,requests,m,seed+52,"original",2) for m in METHODS}
    proposals={"A":None,**{m:v["proposal"] for m,v in methods.items()}}
    original=panel(s,proposals,seed,"original")
    follow={}
    if world=="locked":
        history=old+[r["receipt"] for g in methods["joint"]["journal"] for r in g["trials"]]
        previously_forbidden={r["x"] for r in requests if not r["authorized"]}
        for kind,tier in (("stay_locked","original"),("unlocked","unlock")):
            options=recipes(history,s.authorized,tier,kind)
            if tier=="unlock":
                options=[r for r in options if r["x"] in previously_forbidden]
            result=search(s,history,options,"joint",seed+1094,tier,1)
            proof=panel(s,{"A":None,kind:result["proposal"]},seed+411,tier)
            follow[kind]=dict(requests=options,method=result,whole=proof)
    return dict(seed=seed,world=world,old=old,requests=requests,methods=methods,original=original,
                follow=follow,external=s.seal())

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def write(p,v):
    with p.open("x",encoding="utf8") as f:json.dump(v,f,indent=2,allow_nan=False)
def stamp():return datetime.now(timezone.utc).isoformat()
def main():
    d=HERE/"run1";d.mkdir()
    files=[HERE/f for f in ("contract.json","MODEL.md","run_relay.py")]
    files += [ROOT/"design.py",SOURCE/"relay.py",SOURCE/"mechanism.py",
              ROOT.parent/"factor_trial_v250"/"program.py"]
    pins={str(f):sha(f) for f in files};start=time.perf_counter()
    write(d/"start.json",dict(utc=stamp(),inputs=pins))
    totals=Counter()
    try:
        with gzip.open(d/"cases.jsonl.gz","xt",encoding="utf8",compresslevel=3) as f:
            for i in range(C["base_seeds"]):
                for w in C["worlds"]:
                    z=one(C["start"]+i,w)
                    f.write(json.dumps(z,separators=(",",":"),allow_nan=False)+"\n")
                    totals.update(cases=1,requests=z["external"]["requests"],stages=z["external"]["stages"])
                    assert totals["requests"]<=C["cap_receipts"]
        assert all(sha(Path(k))==v for k,v in pins.items())
        done=dict(exit=0,utc=stamp(),seconds=time.perf_counter()-start,counts=totals,optimizer_steps=0)
        write(d/"native.json",done);print(json.dumps(done),flush=True)
    except BaseException as e:
        write(d/"error.json",dict(exit=1,utc=stamp(),kind=type(e).__name__,detail=str(e),partial=totals))
        raise
if __name__=="__main__":main()
