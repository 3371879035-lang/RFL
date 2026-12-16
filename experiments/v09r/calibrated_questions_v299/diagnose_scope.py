"""Post-run diagnosis: can repeated real no-effect replies turn off a draft edit?"""
from collections import Counter,defaultdict
from dataclasses import asdict
import gzip
import json

from run_299 import HERE,compile_source,write
from run_298 import prefix_bits
from audit_298 import fact_from
from audit_296 import relation
from rfl_scope_learning import Context,EditKey,Scope


def main():
    out=HERE/"diagnostic1"
    out.mkdir()
    man=json.loads((HERE/"run1/start.json").read_bytes())
    assert json.loads((HERE/"audit_launch1/exit.json").read_bytes())["code"]==0
    c=man["contract"]
    aggregate={a:defaultdict(Counter) for a in c["arms"]}
    examples=[]
    cohorts=[compile_source(s,c["neighbors"]) for s in man["sources"]]
    for path in sorted((HERE/"run1/data").iterdir()):
        with gzip.open(path,"rt",encoding="utf8") as f:
            log=json.load(f)
        _,b,_,origin=cohorts[log["source"]]
        source_keys=Scope(origin,(),c["neighbors"]).keys()
        notes=defaultdict(list)
        held={}
        for e in log["events"]:
            k=e["kind"]
            if k=="actual":
                notes[e["arm"]].append(fact_from(e["evidence"]))
            elif k=="run" and e["role"]=="held_basis":
                held[e["case"]]=e
        scopes={a:Scope(origin,tuple(notes[a]),c["neighbors"]) for a in c["arms"]}
        sources={(f.root,f.context.key):f for f in origin}
        recent={a:{f.root:f for f in s.destination} for a,s in scopes.items()}
        for d in log["events"]:
            if d.get("role")!="held_proposal":
                continue
            a,x=d["arm"],d["case"]
            ref=held[x]
            pair=zip(ref["trace"],d["trace"])
            point=next((j for j,(v,w) in enumerate(pair) if v["at"]["action"]!=w["at"]["action"]),None)
            if point is None:
                assert ref["trace"]==d["trace"]
                continue
            assert ref["trace"][:point]==d["trace"][:point]
            rt,dt=ref["trace"][point]["at"],d["trace"][point]["at"]
            assert rt["x"]==dt["x"]
            key=EditKey(point,rt["action"],dt["action"])
            context=Context(key,tuple(rt["x"]),prefix_bits(b,ref,point))
            v=scopes[a].consult(context)
            assert v.mean>0
            applied=relation(d["result"],ref["result"])
            g=aggregate[a]
            g["applied"][applied]+=1
            donors=[sources[r,key] for r in v.from_roots]
            fresh=[recent[a][r] for r in v.to_roots]
            if key not in source_keys:
                g["new_key"][applied]+=1
            if all(f.state>=0 for f in (*donors,*fresh)) and sum(f.state==0 for f in fresh)>=2:
                g["no_consulted_negative_at_least_two_recent_zero"][applied]+=1
                if key not in source_keys:
                    g["new_key_no_consulted_negative_at_least_two_recent_zero"][applied]+=1
                if applied in ("loss","trade") and not any(y["arm"]==a for y in examples):
                    examples.append(dict(arm=a,seed=log["seed"],source=log["source"],case=x,
                                         context=asdict(context),reference=ref["result"],proposal=d["result"],
                                         consulted_sources=[asdict(f) for f in donors],
                                         consulted_receiving=[asdict(f) for f in fresh],
                                         mass=v.mass,mean=v.mean))
    write(out/"scope.json",dict(counts=aggregate,examples=examples,
          scope="Already completed held proposal comparisons, not learner inputs. Conditional per actual edit; no independent sample count or claim about untried edits."))
    print(json.dumps(aggregate,indent=2))


if __name__=="__main__":
    main()
