"""No physical rerun: check chronological choices, stored physics, and independent whole retention."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

from run_321 import (C,HERE,OUT,REPO,Drive,digest,hit,jobs,normalize,read,recover,rr,study,write)
from review_320 import Tape
from audit_296 import physical,relation
from rfl_recurrence import subset_value

AN=HERE/"analysis1"


class Replay(Tape):
    def run(self,_,events,r,ps,plan,proposed,role):
        e=self.order.popleft()
        assert (e["case"],e["role"])==(r,role)
        physical(e,self.specs[str(r)])
        d=Drive(ps,plan,proposed)
        trace=rr(e).trace
        for t,s in enumerate(trace):
            assert d.act(t,s.at.x,s.at.base,trace[:t])==s.at.action
        assert normalize(d.route)==e["route"] and d.old.old.base.base.base.core.fork==e["fork"]
        events.append(e)
        return e


def choice(row,d):
    h=hit(row,d,"entry")
    return h["offer"]["mode"] if h is not None else "unreached"


def match(a,b,d):
    z=hit(a,d,"entry")
    assert z==hit(b,d,"entry")
    if choice(a,d) not in ("watch","ask"):
        assert a["trace"]==b["trace"] and a["result"]==b["result"]
        return False
    t=z["t"]
    assert a["trace"][:t+1]==b["trace"][:t+1]
    u,v=hit(a,d,"answer"),hit(b,d,"answer")
    assert (u is None)==(v is None)
    moved=(u is not None and u["action"]!=v["action"])
    if u is not None:
        assert (u["t"],u["reply"],u["open"],u["prior"],u["precommit"])==(
                v["t"],v["reply"],v["open"],v["prior"],v["precommit"])
        assert u["t"]==t+1
        assert v["advice"]==(u["precommit"] if u["open"] else None)
    if not moved:
        assert a["trace"]==b["trace"] and a["result"]==b["result"]
    return moved


def fact(y,d):
    a=hit(y,d,"entry")
    b=hit(y,d,"answer")
    return dict(entry=a,answer=b,result=y["result"],steps=len(y["trace"]))


def compare(s,rows,d,stage,w,ex,adopted):
    base=rows["current"]
    measured=rows["measured"]
    answer=rows["matched"]
    m={k:choice(v,d) for k,v in rows.items() if k not in ("current","installed")}
    rt=m["measured"]
    pt=m["projected"]
    flipped=match(measured,answer,d)
    assert rt==m["matched"]
    if rt!="watch":
        y=rows["without_natural"]
        assert measured["trace"]==y["trace"] and measured["result"]==y["result"]
    elif rt=="watch":
        t=hit(measured,d,"entry")["t"]
        assert measured["trace"][:t+1]==base["trace"][:t+1]
    d0=relation(measured["result"],base["result"])
    for name,v in rows.items():
        s[stage+"_"+name+"_both"]+=v["result"]==3
        s[stage+"_"+name+"_steps"]+=len(v["trace"])
        s[stage+"_"+name+"_vs_current_"+relation(v["result"],base["result"])]+=1
        if name not in ("measured","current","installed"):
            s[stage+"_measured_vs_"+name+"_"+relation(measured["result"],v["result"])]+=1
        if name in m:
            label=m[name]
            s[stage+"_"+name+"_chose_"+label]+=1
            if label in ("ask","watch"):
                h=hit(v,d,"answer")
                if h is not None and h["open"]:
                    s[stage+"_"+name+"_executed_second_"+label]+=h["action"]!=h["prior"]
    s[stage+"_measured_"+rt+"_vs_current_"+d0]+=1
    if rt!=pt:
        s[stage+"_route_"+pt+"_to_"+rt]+=1
        relation_to_projection=relation(measured["result"],rows["projected"]["result"])
        s[stage+"_route_change_"+relation_to_projection]+=1
        if stage=="held":
            ex.setdefault("rerouted_"+relation_to_projection,
                          dict(case=base["case"],wave=w,measured=fact(measured,d),projected=fact(rows["projected"],d),
                               outcomes={name:z["result"] for name,z in rows.items()}))
    if flipped:
        rel=relation(measured["result"],answer["result"])
        s[stage+"_true_feedback_flip_"+rt+"_"+rel]+=1
        if stage=="held":
            ex.setdefault("feedback_"+rt+"_"+rel,
                          dict(case=base["case"],wave=w,measured=fact(measured,d),matched=fact(answer,d),
                               outcomes={name:z["result"] for name,z in rows.items()}))
    if rt=="watch":
        rel=relation(measured["result"],rows["without_natural"]["result"])
        s[stage+"_watch_vs_without_"+rel]+=1
        if stage=="held":
            ex.setdefault("watch_vs_without_"+rel,
                          dict(case=base["case"],wave=w,measured=fact(measured,d),without=fact(rows["without_natural"],d),
                               outcomes={name:z["result"] for name,z in rows.items()}))
    if stage=="panel" and adopted!="current":
        v=rows[adopted]
        if m[adopted]=="watch" and relation(v["result"],base["result"])=="gain":
            h=hit(v,d,"answer")
            assert h and h["open"] and h["action"]!=h["prior"]
            s["retained_watch_panel_gains"]+=1
            ex.setdefault("retained_watch_panel_gain",
                          dict(case=base["case"],wave=w,selected=adopted,plan=fact(v,d),base=base["result"],
                               matches_matched=v["result"]==answer["result"]))
        if adopted=="measured" and flipped:
            s["retained_measured_panel_"+rt+"_feedback_"+relation(v["result"],answer["result"])]+=1


def summarize(z):
    s=Counter()
    ex={}
    modes=[]
    groups=defaultdict(dict)
    choices={}
    token=None
    for e in z["events"]:
        k=e["kind"]
        if k=="cycle":
            w=e["wave"]
            token=e["token"]
        elif k=="receipt":
            a=e["mode"]
            f=e["fact"]
            assert (f["after"] is None)==(f["reply"] is None)
            if a=="watch":
                assert f["alone"]==f["reference"] and f["probe"]==f["frame"][-2]
            else:
                assert f["probe"]!=f["frame"][-2]
            s[f"development_{a}_sites"]+=1
            s[f"development_{a}_opened"]+=f["reply"] is not None
            s[f"development_{a}_paid_steps"]+=e["new_steps"]
            s[f"development_{a}_paid_episodes"]+=e["new_episodes"]
        elif k=="delivered":
            f=e["fact"]
            s["practice_bound"]+=1
            for j,m in enumerate(("direct","natural","paid"),1):
                s["practice_"+m+"_active"]+=f["choices"][j-1]["mode"]!="keep"
                s["practice_"+m+"_vs_current_"+relation(f["results"][j],f["results"][0])]+=1
        elif k=="run":
            name=e["role"]
            s["episodes"]+=1
            s["steps"]+=len(e["trace"])
            s["cost_"+name.split("_")[0]]+=len(e["trace"])
            if name.startswith(("panel_","held_")):
                stage,m=name.split("_",1)
                groups[w,stage,e["case"]][m]=e
            if name=="ordinary":
                s["ordinary_both"]+=e["result"]==3
                for d,m in enumerate(modes):
                    rt=choice(e,d)
                    if rt not in ("watch","ask"):
                        continue
                    s[f"ordinary_retained_{m}_{rt}"]+=1
                    a=hit(e,d,"answer")
                    if a is not None and a["open"] and a["action"]!=a["prior"]:
                        s[f"ordinary_changed_{rt}"]+=1
                        ex.setdefault("ordinary_"+rt,dict(case=e["case"],wave=w,
                                      plan=fact(e,d),selected=m,token=token))
        elif k=="adopt":
            m=e["decision"]["role"]
            choices[w]=m
            s["adopt_"+m]+=1
            if m!="current":
                modes.append(m)
    for (w,stage,root),rows in groups.items():
        d=sum(choices[j]!="current" for j in range(w))
        compare(s,rows,d,stage,w,ex,choices[w])
    return dict(seed=z["seed"],source=z["source_seed"],final=z["final"],counts=s,examples=ex,adoptions=choices)


def one(job):
    i,s,*args=job
    ps,anchor,token,proposed,src=recover(i,*args)
    z=read(OUT/"data"/f"{s}.json.gz")
    assert (z["seed"],z["index"],z["initial"],z["source_seed"])==(s,i,token,src)
    tape=Replay(z)
    expected=study(tape,ps,anchor,token,proposed,C,s,run=tape.run)
    assert normalize(expected)=={k:v for k,v in z.items() if k not in ("seed","index","source_seed")}
    return summarize(z)


def main():
    AN.mkdir()
    before,after=(json.loads((OUT/f"{f}.json").read_bytes()) for f in ("start","exit"))
    assert before["contract"]==C and after["code"]==0
    assert all(digest(REPO/k)==v for k,v in before["inputs"].items())
    with ProcessPoolExecutor(max_workers=C["workers"]) as pool:
        per=list(pool.map(one,jobs()))
    totals=Counter()
    for row in per:
        totals.update(row["counts"])
    assert (totals["episodes"],totals["steps"])==(after["totals"]["episodes"],after["totals"]["steps"])
    perlife={}
    for m in ("current","projected","matched","without_natural","natural_only"):
        values=[r["counts"]["held_measured_both"]-r["counts"]["held_"+m+"_both"] for r in per]
        perlife[m]=dict(higher=sum(v>0 for v in values),lower=sum(v<0 for v in values),
                        equal=sum(v==0 for v in values),overall=sum(values))
    write(AN/"summary.json",dict(counts=totals,per_life_both=perlife,inputs=len(before["inputs"])))
    write(AN/"per_life.json",per)
    print(totals["episodes"],totals["steps"],totals["held_measured_chose_watch"],totals["held_measured_chose_ask"],
          totals["held_route_change_gain"],totals["held_route_change_loss"],flush=True)


if __name__=="__main__":
    main()

