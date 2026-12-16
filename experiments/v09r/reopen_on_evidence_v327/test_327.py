
"""Semantics probes, not environment episodes."""
from types import SimpleNamespace

from run_327 import C, MODES, Drive, Layer, collect, jobs, recover
from rfl_reopen_on_evidence_v327 import Book, Frame, Question, Site, Trial, log_evidence


def point(root,t=2,k=0):
    first=Site(root,1,(0,0,3),(1,0,3),0)
    return Frame(first,Site(root,t,(t-1,k,3),(t,k,3),0))


def test_hidden_response_has_same_clock_and_different_predictions():
    init=Book({})
    facts=[]
    for i in range(10):
        for b in (1,2):
            q=Question(point(i,k=i%2),b)
            e=init.forecast(q)
            facts.append(Trial(q,0,3 if b==1+i%2 else 0,(14,14),(e.clock,e.live)))
    book=Book({},facts)
    a,b=point(13,k=0),point(14,k=1)
    assert book.forecast(Question(a,1)).clock==book.forecast(Question(b,1)).clock
    assert book.propose(a,"live")[0]==1 and book.propose(b,"live")[0]==2
    assert init.propose(a,"learned")[0] is None


def test_actual_answers_can_teach_trust_against_the_clock():
    init=Book({})
    q=Question(point(5),1)
    e=init.forecast(q)
    stronger=tuple((.1,.8,.05,.05) if i==0 else v for i,v in enumerate(e.live))
    trial=Trial(q,0,3,(14,13),(e.clock,stronger))
    book=Book({},[trial])
    assert log_evidence(trial)>0
    assert book.forecast(q).trust>.5
    worse=Trial(q,0,0,(14,13),(e.clock,stronger))
    assert log_evidence(worse)<0 and Book({},[worse]).forecast(q).trust<.5
    distinct=Question(point(5,3),1)
    scan=Trial(distinct,0,3,(14,13),(e.clock,stronger))
    b=Book({},[trial,scan])
    assert b.examples[q.key].unique==1 and b.examples[q.key].per_root.sum()==1.


def test_exact_same_paid_path_can_be_shared_but_both_costs_remain():
    base=dict(case=1,result=3,trace=[dict(at=dict(x=(t,0,3),action=0)) for t in range(5)])
    points=[point(1,2),point(1,3)]
    made=[]
    def trial(t,b):
        made.append((t,b))
        z=[*base["trace"][:t],dict(at=dict(x=(t,0,3),action=b)),*base["trace"][t+1:]]
        return dict(case=1,result=1,trace=z)
    e=[]
    out=collect(e,base,points,{"active":Book({}),"cover":Book({})},"scheduled",trial,(1,2,3,0))
    assert made==[(2,1),(3,1)]
    assert out["active"]==out["cover"]
    assert all(p.steps==(5,5) for p in out["active"])
    assert all(p.question.action==1 and p.native==3 and p.alternative==1 for p in out["cover"])


class Lower:
    def __init__(self):
        self.route=[]
    def act(self,*args):
        self.route.append(dict(free=True,decisions=[]))
        return 0


class ChangingMind:
    def propose(self,f,mode):
        return (1 if f.now.current[1]>1 else None), 1, SimpleNamespace(
            clock_value=0.,live_value=0.,trust=.5,count=0)


def test_defer_does_not_consume_decision_right():
    def simulate(mode):
        d=Drive.__new__(Drive)
        d.root,d.old,d.origin,d.finished,d.route=1,Lower(),{},set(),[]
        d.layers=(Layer(mode,ChangingMind()),)
        before={"at":{"x":[0,0,3],"action":0},"made":0,"heat":0,"damaged":False,"missed":False}
        a=d.act(1,(1,0,3),0,[before])
        b=d.act(2,(2,4,3),0,[before,before])
        c=d.act(3,(3,4,3),0,[before,before,before])
        return a,b,c
    assert simulate("one")== (0,0,0)
    assert simulate("learned")== (0,1,0)


def test_v326_real_retained_plan_is_read_without_new_experiment():
    i,_,*a=jobs()[61]
    _,plan,tag,_,source=recover(i,*a)
    assert source==32655061 and isinstance(tag,str) and plan.prior.layers


def test_contract_bills_all_physical_trials_and_complete_programs():
    cap=len(C["zones"])*(C["ordinary_each"]+C["diagnostic_each"]
                         +(1+len(MODES))*C["panel_each"]+(2+len(MODES))*C["held_each"])
    cap+=4*(C["planned"]+C["after_failure"])
    assert C["max_episodes"]==cap*C["life_count"]*len(C["worlds"])
    assert C["max_steps"]==14*C["max_episodes"]
