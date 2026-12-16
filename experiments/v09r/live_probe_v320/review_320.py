"""Stored replay: check observed actions, physical facts, budget, whole adoption, and use."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import json

from run_320 import (C,HERE,MODES,OUT,REPO,Drive,digest,hit,jobs,normalize,read,recover,rr,study,write)
from audit_296 import physical,relation

AN=HERE/"analysis1"


class Tape:
    def __init__(self,z):
        self.z=z
        self.order=deque(e for e in z["events"] if e["kind"]=="run")
        self.specs=z["worlds"]
        self.used=set()

    def set_world(self,name):
        pass

    def allocate(self,offset,n,zone):
        r=tuple(range(offset,offset+n))
        assert not self.used.intersection(r) and all(str(k) in self.specs for k in r)
        self.used.update(r)
        return r

    def archive(self):
        assert not self.order and len(self.used)==len(self.specs)
        return self.specs

    def run(self,_,events,r,ps,plan,proposed,role):
        e=self.order.popleft()
        assert (e["case"],e["role"])==(r,role)
        physical(e,self.specs[str(r)])
        q=Drive(ps,plan,proposed)
        trace=rr(e).trace
        for t,s in enumerate(trace):
            assert q.act(t,s.at.x,s.at.base,trace[:t])==s.at.action
        assert normalize(q.route)==e["route"]
        assert q.old.base.base.base.core.fork==e["fork"]
        events.append(e)
        return e


def paired(l,m,d):
    e=hit(l,d,"entry")
    assert e==hit(m,d,"entry")
    asked=e is not None and e["offer"]["mode"]=="ask"
    if not asked:
        assert l["trace"]==m["trace"] and l["result"]==m["result"]
        return dict(asked=False)
    t=e["t"]
    a,b=l["trace"],m["trace"]
    assert e["offer"]["info"]>0
    assert a[:t+1]==b[:t+1]
    assert a[t]["at"]["action"]==b[t]["at"]["action"]==e["offer"]["action"]!=e["frame"][-2]
    u,v=hit(l,d,"answer"),hit(m,d,"answer")
    assert (u is None)==(v is None)
    if u is None:
        assert a==b and l["result"]==m["result"]
        return dict(asked=True,opened=False,flip=False)
    assert (u["t"],u["open"],u["reply"],u["prior"],u["blind"])==(
            v["t"],v["open"],v["reply"],v["prior"],v["blind"])
    assert u["t"]==t+1
    if u["open"]:
        assert v["advice"]==e["offer"]["commit"]
    else:
        assert u["action"]==v["action"]==u["prior"]
    differ=u["action"]!=v["action"]
    if not differ:
        assert a==b and l["result"]==m["result"]
    return dict(asked=True,opened=u["open"],flip=differ,entry=e,live=u,matched=v)


def whole(c, rows, d, stage, w, example):
    x=rows["current"]
    a=rows["live"]
    b=rows["matched"]
    delta=paired(a,b,d)
    for m,y in rows.items():
        c[f"{stage}_{m}_both"]+=y["result"]==3
        c[f"{stage}_{m}_steps"]+=len(y["trace"])
        c[f"{stage}_{m}_vs_current_"+relation(y["result"],x["result"])]+=1
        if m not in ("current","installed","live"):
            c[f"{stage}_live_vs_{m}_"+relation(a["result"],y["result"])]+=1
    for k in ("asked","opened","flip"):
        c[f"{stage}_{k}"]+=delta.get(k,False)
    if not delta.get("asked"):
        return
    t=hit(a,d,"entry")["t"]
    s,u=a["trace"][t],x["trace"][t]
    assert a["trace"][:t]==x["trace"][:t] and s["at"]["x"]==u["at"]["x"]
    c[f"{stage}_probe_introduced_immediate_loss"]+=any(s[k] and not u[k] for k in ("damaged","missed"))
    c[f"{stage}_probe_avoided_immediate_loss"]+=any(u[k] and not s[k] for k in ("damaged","missed"))
    for m in ("current","matched","commit","direct","coverage"):
        v=rows[m]
        c[f"{stage}_after_probe_vs_{m}_"+relation(a["result"],v["result"])]+=1
    if delta.get("flip"):
        contrast=relation(a["result"],b["result"])
        c[f"{stage}_flip_"+contrast]+=1
        if stage=="held":
            z=dict(case=a["case"],wave=w,info=delta,
                   outcomes={k:v["result"] for k,v in rows.items()},
                   steps={k:len(v["trace"]) for k,v in rows.items()})
            example.setdefault("feedback_flip_"+contrast,z)


def summarize(z):
    totals=Counter()
    out={}
    layers=[]
    groups=defaultdict(dict)
    wave=None
    adoption={}
    distinct={}
    for e in z["events"]:
        k=e["kind"]
        if k=="cycle":
            wave=e["wave"]
            depth=len(layers)
            active=e["token"]
            distinct={}
            continue
        if k=="request":
            arm=e["arm"]
            totals[f"questions_{arm}"]+=1
            totals[f"question_{arm}_informed"]+=e["offer"]["info"]>1e-12
            totals[f"question_{arm}_onsite"]+=e["physical"]
            if arm=="active":
                distinct[e["root"]]=e["offer"]["action"]
            if arm=="coverage":
                totals["questions_same_probe"]+=distinct[e["root"]]==e["offer"]["action"]
        elif k=="receipt":
            arm=e["arm"]
            f=e["fact"]
            totals[f"bill_{arm}_steps"]+=e["steps"]
            totals[f"bill_{arm}_episodes"]+=e["runs"]
            totals[f"observed_{arm}"]+=f["reply"] is not None
            totals[f"first_alone_{arm}_"+relation(f["alone"],f["reference"])]+=1
            assert (f["after"] is None)==(f["reply"] is None)
            if f["after"] is not None:
                totals[f"alternative_{arm}_improving"]+=sum(relation(y,f["alone"])=="gain" for y in f["after"])
                totals[f"alternative_{arm}_losing"]+=sum(relation(y,f["alone"])=="loss" for y in f["after"])
        elif k=="run":
            r=e["role"]
            totals["episodes"]+=1
            totals["steps"]+=len(e["trace"])
            totals[f"physical_{r.split('_')[0]}_steps"]+=len(e["trace"])
            if r.startswith(("panel_","held_")):
                stage,m=r.split("_",1)
                groups[wave,stage,e["case"]][m]=e
            if r=="ordinary":
                totals["ordinary_both"]+=e["result"]==3
                for j,m in enumerate(layers):
                    h=hit(e,j,"entry")
                    if h is None or h["offer"]["mode"]!="ask":
                        continue
                    totals[f"ordinary_retained_{m}_probe"]+=1
                    answer=hit(e,j,"answer")
                    if m=="live" and answer and answer["open"]:
                        fixed=answer["prior"] if answer["blind"] is None else answer["blind"]
                        moved=answer["action"]!=fixed
                        totals["ordinary_live_follow_changed"]+=moved
                        if moved:
                            out.setdefault("ordinary_live_follow_changed",
                                        dict(case=e["case"],wave=wave,choice=h,observed=answer,
                                             result=e["result"],retained=active))
        elif k=="adopt":
            m=e["decision"]["role"]
            totals["adopt_"+m]+=1
            if m!="current":
                layers.append(m)
            adoption[wave]=m
    for (w,stage,root),rows in groups.items():
        d=sum(adoption[j]!="current" for j in range(w))
        whole(totals,rows,d,stage,w,out)
        if stage=="panel" and adoption[w]=="live":
            t=paired(rows["live"],rows["matched"],d)
            if t.get("flip"):
                v=relation(rows["live"]["result"],rows["matched"]["result"])
                totals["live_selected_panel_flip_"+v]+=1
                out.setdefault("live_selected_panel_flip_"+v,
                               dict(case=root,wave=w,trajectory=t,
                                    outcomes={k:v["result"] for k,v in rows.items()}))
    return dict(seed=z["seed"],source=z["source_seed"],final=z["final"],counts=totals,examples=out)


def one(j):
    i,s,*arg=j
    ps,anchor,tag,proposed,parent=recover(i,*arg)
    z=read(OUT/"data"/f"{s}.json.gz")
    assert (z["seed"],z["index"],z["initial"],z["source_seed"])==(s,i,tag,parent)
    t=Tape(z)
    again=study(t,ps,anchor,tag,proposed,C,s,run=t.run)
    assert normalize(again)=={k:v for k,v in z.items() if k not in ("seed","index","source_seed")}
    return summarize(z)


def main():
    AN.mkdir()
    start,end=(json.loads((OUT/f"{k}.json").read_bytes()) for k in ("start","exit"))
    assert end["code"]==0 and start["contract"]==C
    assert all(digest(REPO/k)==v for k,v in start["inputs"].items())
    work=jobs()
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        z=list(pool.map(one,work))
    sums=Counter()
    for r in z:
        sums.update(r["counts"])
    assert sums["steps"]==end["totals"]["steps"] and sums["episodes"]==end["totals"]["episodes"]
    pairs={}
    for m in ("current","matched","commit","direct","coverage"):
        delta=[r["counts"]["held_live_both"]-r["counts"][f"held_{m}_both"] for r in z]
        pairs[m]=dict(increase=sum(v>0 for v in delta),decrease=sum(v<0 for v in delta),
                      unchanged=sum(v==0 for v in delta),
                      net_both=sum(delta))
    write(AN/"per_life.json",z)
    write(AN/"summary.json",dict(counts=sums,per_life_both=pairs,source=str(OUT),inputs=len(start["inputs"])))
    print(sums["episodes"],sums["steps"],sums["held_asked"],sums["held_flip"],flush=True)


if __name__=="__main__":
    main()

