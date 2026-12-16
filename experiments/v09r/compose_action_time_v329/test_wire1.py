
from dataclasses import asdict
from copy import deepcopy

import pytest
from run_329 import Question, V328, jobs, observed, read, restore, rr
from run_wire1 import WIRE, all_jobs, canonical_archive, path, untouched


def test_exact_equality_across_wire_boundary_keeps_every_state_check():
    z=read(V328/"run1/data/32857000.json.gz")
    base=next(r for r in z["events"] if r.get("role")=="self_base")
    t=2
    trace=asdict(rr(base))["trace"]
    assert type(trace[0]["at"]["x"]) is tuple and type(base["trace"][0]["at"]["x"]) is list
    current=base["trace"][t]["at"]
    from run_329 import Frame, site
    f=site(base["case"],t,current["x"],current["action"],base["trace"][t-1])
    b=(f.action+1)%4
    q=Question(Frame(f,f),b)
    variant=dict(case=base["case"],result=base["result"],trace=trace)
    trace[t]["at"]["action"]=b
    native=canonical_archive(variant,"archive_join")
    assert observed(q,base,native).q==q
    faulty=deepcopy(native)
    faulty["trace"][0]["heat"]+=1
    with pytest.raises(AssertionError):
        observed(q,base,faulty)


def test_missing_first_archive_pair_is_excluded_without_touching_original_sources():
    i,_,*a=jobs()[0]
    *_,stages=restore(i,*a)
    p,lost=untouched(stages)
    assert lost is not None
    w,r=lost["stage"],lost["case"]
    assert r in stages[w]["questions"] and r not in p[w]["questions"]
    assert sum(len(x["questions"]) for x in stages)==1+sum(len(x["questions"]) for x in p)


def test_completed_original_members_are_not_scheduled_as_fresh_work():
    for i,k,*_ in all_jobs():
        if i in WIRE["retained_indices"]:
            assert path(i,k).exists() and k==32958000+i
        else:
            assert k==32959000+i and not path(i,k).parent.parent.name=="run1"
