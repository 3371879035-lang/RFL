import numpy as np
from run_323 import C
from rfl_prospective_unknown_v323 import Model,Site,Fact,Visit,Want,allocate,conditional


def s(k=0,mask=3):
    return Site(k,2,(2,1,1),(2,1,mask),0)


def test_unobserved_harm_not_a_factual_zero():
    m=Model([Visit(s(i),3) for i in range(1,9)])
    x=s()
    g,p,q,_=m.view.law(x,1)
    d,_,_,_=m.view.law(x,1,True)
    assert g.missing==1 and g.local==0 and d.prior_harm==0 and g.prior_harm>0
    for i in range(1,5):
        m.hear(Fact(s(i),1,3,3,(13,13)))
    z=m.view.law(x,1)[0]
    assert z.prior_harm<g.prior_harm and 0<z.missing<1 and z.healthy_pairs==4


def test_already_lost_goal_is_not_recoverable_label():
    m=Model([Visit(s(1,1),1)])
    _,p,q,_=m.view.law(s(0,1),2)
    assert np.all(p[2:]==0) and np.all(q[:,2:]==0)
    assert np.isclose(q[1].sum(),1)


def test_action_relevant_question_uses_only_hypothetical_trial_answers():
    w=Want(s(),1,"grounded")
    m=Model()
    q=m.view.ask(w)
    assert q.info>=0 and q.want==w and q.local==0
    assert not m.facts and not m.visits
    x=allocate(m.view,(w,Want(s(7),3,"grounded"),Want(s(8),1,"grounded")),2)
    assert all(len(z)==2 and len({p.want.site.root for p in z})==2 for z in x.values())


def test_historical_and_actual_pair_support_never_share_a_root():
    m=Model([Visit(s(1),3)],[Fact(s(1),2,3,1,(13,13)),Fact(s(2),2,2,2,(14,14))])
    n,far,N,H=m.view.rows(s(),2)
    assert n.sum()==2 and far.sum()==0 and N==2 and H==1
    n,far,N,H=m.view.rows(s(),2,1)
    assert n.sum()==1 and far.sum()==0 and N==1 and H==0


def test_cost_cap():
    c=C
    n=3*(c["ordinary_each"]+c["diagnostic_each"]+c["scout_each"]+5*c["panel_each"]+7*c["held_each"])
    assert (n+c["failure_buy"]+2*c["prospective_buy"])*c["life_count"]*len(c["worlds"])==c["max_episodes"]
    assert 14*c["max_episodes"]==c["max_steps"]

