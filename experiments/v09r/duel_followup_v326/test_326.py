
from run_326 import ARMS, C, MODES, collect
from rfl_duel_followup_v326 import Book, Trio, dominance
from rfl_response_crossover_v325 import Next
from run_325 import Site


def reached(i, reply=0):
    return Next(Site(i,2,(1,6,3),(1,1,3),0),0,(reply,0,0,0),(3,6,3),0)


def trio(i,reply,a,b):
    return Trio(reached(i,reply),(1,2),(0,a,b),(14,14,14))


def test_pair_is_not_a_difference_of_separately_scored_goals():
    assert dominance(1,2)==0 and dominance(3,1)==1 and dominance(1,3)==-1
    data = Book(trials=[trio(i,0,1,3 if i%2 else 2) for i in range(8)])
    n = reached(9)
    s = data.estimates(n,"live")
    assert s[1]==s[2]>0
    assert data.read(n,"marginal")[0]==1 and data.read(n,"live")[0]==2
    assert len(data.rows)==16 and len(data.trials)==8


def test_actual_response_can_choose_between_two_valid_actions():
    data = Book(trials=[trio(i,i%2,3,1) if i%2 else trio(i,0,1,3) for i in range(8)])
    assert data.read(reached(20),"live")[0]==2
    assert data.read(reached(21,1),"live")[0]==1
    assert data.read(reached(20),"masked")==data.read(reached(21,1),"masked")
    assert Book().read(reached(20),"live")[0] is None


def test_active_asks_real_alternatives_and_does_not_need_the_answer():
    n = reached(10)
    data = Book(trials=[trio(i,0,1,3 if i%2 else 2) for i in range(8)])
    pair,reason = data.question(n,"duel",(3,2,1,0))
    assert pair==(1,2) and reason["paired"]<0==reason["separate"]
    empty,_ = data.question(n,"coverage",(3,2,1,0))
    assert 3 in empty and 0 not in empty and len(empty)==2


def test_only_exactly_identical_replays_share_physical_cost():
    n = reached(10)
    v = lambda a: dict(at=dict(x=[0],action=a))
    runs = []
    def branch(b):
        runs.append(b)
        return dict(case=10,role=f"probe_{b}",trace=[v(0),v(0),v(0),v(b)],result=b)
    base = dict(case=10,role="diagnose_current",trace=[v(0) for _ in range(4)],result=0)
    e = []
    z = collect(n,base,{a:Book() for a in ARMS},e,branch,"scheduled",(1,2,3,0))
    assert runs==[1,2] and z["duel"]==z["coverage"]
    assert all(t.steps==(4,4,4) for t in z.values()) and all(t.outcomes==(0,1,2) for t in z.values())


def test_contract_caps_all_physical_use():
    c = C
    cap = len(c["zones"])*(c["ordinary_each"]+c["diagnostic_each"]+4*c["practice_each"]
                           +(1+len(MODES))*c["panel_each"]+(2+len(MODES))*c["held_each"])
    cap += 4*(c["planned"]+c["failed"])
    assert c["max_episodes"]==cap*c["life_count"]*len(c["worlds"])
    assert c["max_steps"]==14*c["max_episodes"]
