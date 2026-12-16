from run_320 import C,banks
from rfl_live_probe_v320 import Answer,Direct,Memory,ResponseHead,response

X=(7,4,2,4,5,2,6,3,3,0,1)
A=(1,-2,0,0)
B=(1,-1,0,0)


def learn(two=True):
    m=Memory()
    for r in range(28):
        left=r<14
        m.hear(Answer(r,X,2,A if left or not two else B,1,1,
                      (3,0,1,1) if left else (0,3,1,1)))
    return m.view


def test_live_reply_changes_the_second_move():
    a=learn()
    p=a.decide(X,"live")
    assert p.mode=="ask" and p.action==2 and p.info>0 and p.alternatives==2
    assert a.read(X,p,A)[0]==0 and a.read(X,p,B)[0]==1
    assert a.decide(X,"matched")==p
    assert abs(p.informed-p.blind-p.info)<1e-12
    assert a.decide(X,"direct").mode=="keep"
    assert a.decide(X,"commit").mode=="keep"


def test_incompatible_results_without_distinguishing_reply():
    a=learn(False)
    p=next(q for q in a.forecast(X) if q.action==2)
    assert p.info==0 and a.decide(X,"live").mode=="keep"
    h=ResponseHead((A,A),(-1,1))
    assert h.weight_base==1 and not h.scopes


def test_unreached_answer_is_not_a_new_label():
    m=Memory()
    m.hear(Answer(0,X,2,None,0,2,None))
    p=next(q for q in m.view.forecast(X) if q.action==2)
    assert p.samples==1 and p.pre>0 and p.informed==p.blind==p.pre and p.info==0
    assert m.view.decide(X,"live").mode=="act"


def test_same_physical_fact_does_not_count_twice():
    m=Memory()
    a=Direct(4,X,2,0,1)
    m.add_direct(a)
    m.add_direct(a)
    m.hear(Answer(4,X,2,A,0,1,(0,0,1,1)))
    assert m.view.direct==(a,) and len(m.view.replies)==1


def test_plan_caps_bound_every_role():
    c=C
    z=len(c["zones"])
    n=(z*(c["ordinary_each"]+2*c["development_each"]+6*c["panel_each"]+7*c["held_each"])
       +4*(c["shared_queries"]+2*c["arm_queries"]))
    assert n*c["life_count"]*len(c["worlds"])==c["max_episodes"]
    assert 14*c["max_episodes"]==c["max_steps"]

