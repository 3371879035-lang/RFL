from run_325 import C,Site
from rfl_response_crossover_v325 import Entry,Next,Follow,Tail,Rehearsal,KEEP,OBSERVE,DIRECT


def point(k):
    return Site(k,2,(1,6,3),(1,1,3),1)


def context(k,hot):
    x=(10,10,10) if hot else (1,1,1)
    return Next(point(k),1,(1,-1,0,0),x,1)


def test_identical_response_may_require_different_next_action():
    tail=Tail([Follow(context(i,i%2),0,2,0 if i%2 else 3,(14,14)) for i in range(16)])
    a,b=context(20,False),context(21,True)
    assert tail.read(a,"immediate")[0]==tail.read(b,"immediate")[0]==None
    assert tail.read(a,"live")[0]==0 and tail.read(b,"live")[0] is None


def test_crossover_buy_excludes_both_already_natural_actions():
    a=context(0,True)
    b=Next(point(0),2,(2,1,0,0),(2,3,3),3)
    r,_=Tail().clamp(a,b,(3,1,2,0))
    assert r==2


def test_first_choice_learns_delivered_results_of_complete_recipe():
    gate=Entry([Rehearsal(point(i),3,(2,0,3,2),(13,14,12,13)) for i in range(3)])
    assert gate.pick(point(7),3,"live")[0]==OBSERVE
    assert gate.pick(point(7),3,"immediate")[0]==OBSERVE
    assert gate.pick(point(7),3,"direct")[0]==KEEP
    assert gate.pick(point(7),2,"live")[0]==KEEP


def test_bound_counts_every_visible_role():
    c=C
    m=3*(c["ordinary_each"]+c["diagnostic_each"]+4*c["practice_each"]+6*c["panel_each"]+7*c["held_each"])+3*(c["failed"]+c["planned"])
    assert m*c["life_count"]*len(c["worlds"])==c["max_episodes"]
    assert c["max_steps"]==14*c["max_episodes"]

