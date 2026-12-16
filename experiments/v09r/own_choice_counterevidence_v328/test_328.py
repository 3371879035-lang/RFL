
"""Contracts for genuine counterevidence, including nongating alternatives."""
from run_328 import ARMS, C, MODES, disconfirm, jobs, recover
from rfl_own_choice_feedback_v328 import Book, Fact, Frame, Own, Question, Site, alternatives


def point(root,t=2,inc=0,mask=3):
    start=Site(root,1,(0,0,3),(1,0,3),0)
    return Frame(start,Site(root,t,(t-1,0,mask),(t,0,mask),inc))


def test_own_counterevidence_can_replace_instead_of_veto():
    ns={(2,0,3):[50,0,0,0]}
    q=Question(point(20),1)
    old=[Fact(Question(point(i),1),0,3,(14,14)) for i in range(7)]
    old.extend(Fact(Question(point(i),2),0,3,(14,14)) for i in range(3))
    raw=Book(ns,old)
    assert raw.decide(q.frame,"raw")[0]==1
    receipt=Own(Fact(q,2,0,(14,14)),raw.read(q).base,raw.read(q).base)
    changed=Book(ns,old,[receipt])
    assert changed.read(q).base==raw.read(q).base
    assert changed.decide(q.frame,"revise")[0]==2
    assert changed.decide(q.frame,"veto")[0] in (None,1)
    assert changed.read(q).revised<raw.read(q).base
    assert len(changed.tried)==len(old) and changed.pool[q.key].roots==8


def test_positive_self_feedback_is_not_a_veto_map():
    q=Question(point(3),2)
    b=Book({},[],[Own(Fact(q,0,2,(14,13)),0.,.01)])
    assert b.decide(q.frame,"raw")[0] is None and b.decide(q.frame,"revise")[0]==2
    assert not b.base and b.read(q).revised>0
    assert b.errors[q.key].match.scale.sum()==1.


def test_new_hypotheses_vary_one_dimension_and_never_invent_a_site():
    first=point(1,2)
    later=point(1,3)
    wrong=point(1,4,1)
    damaged=point(1,5,0,1)
    q=Question(first,2)
    menu=alternatives(q,(first,later,wrong,damaged),(0,1,2,3))
    assert menu["time"]==(Question(later,2),)
    assert menu["action"]==(Question(first,1),Question(first,3))


def test_equal_budget_and_unique_physical_paths():
    f=point(1,2)
    q=Question(f,1)
    ref=dict(case=1,result=2,trace=[dict(at=dict(x=(t,0,3),action=0)) for t in range(6)])
    asks=[]
    def branch(t,b,role):
        asks.append((t,b))
        v=list(ref["trace"])
        v[t]=dict(at=dict(x=(t,0,3),action=b))
        return dict(case=1,result=3,trace=v)
    e=[]
    out=disconfirm(e,ref,Fact(q,2,0,(6,6)),(f,point(1,3)),
                  {a:Book({}) for a in ARMS},branch,(2,3,1,0))
    assert asks==[(2,2),(3,1)] and out["active"]==out["coverage"]
    assert all(z.steps==(6,6) for z in out["active"])
    assert all(z.native==2 and z.changed==3 for z in out["coverage"])


def test_restore_real_v327_installation_and_only_its_exact_records():
    i,_,*a=jobs()[6]
    _,p,tag,_,nom,tried,own,source=recover(i,*a)
    assert tag=="32756006:0:one" and source==32756006
    assert p.prior.layers and len(own)==4 and all(r.performed==r.raw for r in own)


def test_finite_budget_includes_both_self_paths_all_hypotheses_and_whole_checks():
    z=len(C["zones"])
    cap=z*(C["ordinary_each"]+2*C["probe_each"]+2*C["self_each"]
           +(1+len(MODES))*C["panel_each"]+(2+len(MODES))*C["held_each"])
    cap+=4*C["disconfirm"]
    assert cap*C["life_count"]*len(C["worlds"])==C["max_episodes"]
    assert C["max_steps"]==14*C["max_episodes"]
