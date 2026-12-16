import numpy as np

from run_324 import C,Site,Visit,Fact,Want
from rfl_tested_transfer_v324 import Book,Forecast,Scope,initial_scopes,opportunities,edge


def s(root,value):
    return Site(root,3,(value,4,1),(0,0,3),0)


def rows():
    return [Fact(s(i,j),1,1,y,(13,13)) for i,(j,y) in enumerate(
        [(1,3)]*6+[(9,0)]*6,1)]


def test_relative_hypothesis_is_made_from_actual_conflicts():
    pool=rows()
    z=initial_scopes(pool)
    assert set(z)=={(0,1,3)}
    assert z[0,1,3].axis==0 and z[0,1,3].cv_gain>0
    assert initial_scopes(pool[:6])=={}


def test_actual_feedback_updates_relative_trust_and_keeps_old_rows():
    pool=rows()
    d=Book([Visit(s(i,1),1) for i in range(100,105)],pool)
    f=Fact(s(80,1),1,1,3,(14,13))
    a,b,k=d.hear(f)
    assert a==.5 and b>a and k>0
    assert len(d.facts)==len(pool)+1
    assert d.facts[80,3,1]==f
    assert d.view.law(s(80,1),1)[0].local==len(pool)


def test_transfer_value_excludes_the_paid_site():
    class Fake:
        def law(self,s,b):
            p=np.array([0.,1.,0.,0.])
            q0=np.eye(4); q0[1,:]=[.9,.1,0.,0.]
            q1=np.eye(4); q1[1,:]=[.1,.1,0.,.8]
            f=Forecast(-.9,.7,-.1,2,None,.5,Scope(0,1.,.2,6))
            return f,p,q0,q1
        def opponent(self,s,b):
            return 0.
    a=Want(s(0,1),1,"both")
    b=Want(s(9,2),1,"both")
    q,=opportunities(Fake(),(a,))
    assert q.recipients==q.future==0 and q.local>0
    p,q=opportunities(Fake(),(a,b))
    assert p.recipients==q.recipients==1 and p.future>0 and q.future>0


def test_bound_counts_distinct_actual_world_runs():
    c=C
    m=3*(c["ordinary_each"]+c["diagnostic_each"]+c["source_each"]+c["scout_each"]
         +5*c["panel_each"]+7*c["held_each"])+c["failures"]+c["source_buys"]+3*c["buy"]
    assert m*len(c["worlds"])*c["life_count"]==c["max_episodes"]
    assert c["max_steps"]==14*c["max_episodes"]

