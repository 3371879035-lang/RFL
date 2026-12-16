
"""Materialize exact non-held, own-policy feedback for the next development pass."""
from collections import Counter, defaultdict
from dataclasses import asdict
import gzip
import json

from run_327 import C, HERE, OUT, Frame, Question, digest, read, shared_prefix, site, write
from review_327 import actual, judges
from audit_296 import relation


def extract(z):
    tokens,selected={},{}
    depth=0
    panels=defaultdict(dict)
    for r in z["events"]:
        if r["kind"]=="cycle":
            w,d=r["wave"],depth
            tokens[w]=r["token"]
        elif r["kind"]=="adopt":
            selected[w]=r["chosen"]
            depth+=r["decision"]["role"]!="current"
        elif r.get("role") in ("panel_current","panel_learned"):
            panels[w,d,r["case"]][r["role"][6:]]=r
    facts=[]
    for (w,d,root),pair in panels.items():
        a,b=pair["current"],pair["learned"]
        move=actual(b,d)
        if move is None:
            continue
        first=judges(b,d)[0]
        p,t=first["at"],move["at"]
        assert move["origin"]==p<=t
        shared_prefix(a,b,t)
        x,y=a["trace"][t]["at"],b["trace"][t]["at"]
        assert x["action"]==move["before"]!=move["action"]==y["action"]
        head=site(root,p,a["trace"][p]["at"]["x"],first["before"],a["trace"][p-1])
        now=site(root,t,x["x"],x["action"],a["trace"][t-1])
        u,clock,event,trust,n=move["belief"]
        assert u==y["action"]
        facts.append(dict(wave=w,token=tokens[w],question=asdict(Question(Frame(head,now),u)),
                          expected=(1-trust)*clock+trust*event,listen=(clock,event,trust,n),
                          native=a["result"],altered=b["result"],steps=(len(a["trace"]),len(b["trace"])),
                          is_final_scope=tokens[w]==z["final"],incumbent_kept=selected[w]==tokens[w],
                          late=t>p,source_roles=("panel_current","panel_learned")))
    return facts


def main():
    assert json.loads((HERE/"review1/exit.json").read_bytes())["code"]==0
    target=HERE/"own_counterevidence1"
    target.mkdir()
    n=Counter()
    all_rows=[]
    for i in range(C["life_count"]):
        k=C["seed_start"]+i
        p=OUT/"data"/f"{k}.json.gz"
        z=read(p)
        facts=extract(z)
        for q in facts:
            r=relation(q["altered"],q["native"])
            n["actual_panel_trials"]+=1
            n[f"panel_{r}"]+=1
            if q["late"]:
                n[f"late_{r}"]+=1
            if q["is_final_scope"]:
                n[f"final_scope_{r}"]+=1
            if q["incumbent_kept"]:
                n[f"incumbent_kept_{r}"]+=1
        all_rows.append(dict(seed=k,final=z["final"],source=str(p.relative_to(HERE)),sha256=digest(p),records=facts))
    with gzip.open(target/"receipts.json.gz","xt",encoding="utf-8",compresslevel=3) as f:
        json.dump(all_rows,f,separators=(",",":"),allow_nan=False)
    write(target/"summary.json",dict(counts=n,held_imported=0,physical_rollouts=0,
                 policy="Records are not fed back into V327. Reuse only as development, with the exact matching incumbent token."))
    print(dict(n),flush=True)


if __name__=="__main__":
    main()
