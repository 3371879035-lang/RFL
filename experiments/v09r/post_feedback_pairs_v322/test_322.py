import numpy as np

from run_322 import C
from rfl_post_feedback_pairs_v322 import (Fact,GAIN,LOSS,TRADE,Memory,Site,Visit,tables)


S=Site(0,5,(1,4,2),(3,5,7),1)


def test_same_marginals_do_not_identify_tradeoff():
    p=np.array([0.,.5,.5,0.])
    a=np.zeros((4,4)); a[1,1]=9; a[2,2]=9
    b=a.copy(); b[1,1]=b[2,2]=0; b[1,2]=b[2,1]=9
    ja=tables(p,a,"paired"); jb=tables(p,b,"paired")
    assert np.allclose(ja.sum(axis=0),jb.sum(axis=0)) and np.allclose(ja.sum(axis=1),jb.sum(axis=1))
    assert ja[TRADE].sum()==0 and jb[TRADE].sum()>.8
    assert np.allclose(tables(p,a,"marginal"),tables(p,b,"marginal"))


def test_ordinary_outcome_changes_preference_without_diagnosing_success():
    visits=[Visit(Site(i,5,S.past,S.current,1),3) for i in range(30,51)]
    facts=[Fact(Site(i,5,S.past,S.current,1),2,a,b,(13,13))
           for i,(a,b) in enumerate([(0,2)]*15+[(3,1)]*5,1)]
    m=Memory(visits,facts).view
    assert m.read(S,2,"paired").direction<0
    assert m.read(S,2,"unadjusted").direction>0
    assert m.choose(S,"paired")[0]==1 and m.choose(S,"unadjusted")[0]==2


def test_untested_branch_is_not_a_gain_or_a_loss():
    q=Memory([Visit(S,1)],()).view
    p=q.read(S,2,"marginal")
    assert p.gain==p.loss==p.trade==p.direction==0 and p.samples==0
    assert q.choose(S,"paired")[0]==1


def test_many_observations_from_one_task_do_not_inflate_presence():
    v=[Visit(Site(1,t,(1,t,2),S.current,1),0) for t in range(7)]
    m=Memory(v,[Fact(Site(1,t,S.past,S.current,1),2,0,1,(13,13)) for t in range(7)]).view
    assert m.read(S,2).samples==1
    assert m.read(S,2,exclude=1).samples==0
    assert len(m.by_action[1].rows(S,False,None)[0])==1


def test_contract_caps_explicit_actual_world_runs():
    c=C
    w=c["ordinary_each"]+c["diagnostic_each"]+2*c["prospective_each"]+6*c["panel_each"]+7*c["held_each"]
    assert (len(c["zones"])*w+2*c["buy"])*c["life_count"]*len(c["worlds"])==c["max_episodes"]
    assert c["max_steps"]==14*c["max_episodes"]

