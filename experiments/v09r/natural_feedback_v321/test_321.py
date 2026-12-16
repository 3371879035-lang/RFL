from dataclasses import asdict

from run_321 import C
from rfl_live_probe_v320 import Answer,Offer
from rfl_natural_feedback_v321 import Experience,Practice,Route,KEEP

X=(7,4,2,4,5,2,6,3,3,0,1)
A=(1,-2,0,0)
B=(1,-1,0,0)


def study_calls():
    m=Experience()
    for r in range(32):
        same=r<16
        m.hear(Answer(r,X,0,A if same else B,1,1,(3,0,1,1) if same else (0,3,1,1)))
    return m.freeze()


def test_natural_is_acting_under_the_incumbent_and_the_reply_can_change_the_next_move():
    f=study_calls()
    d,n,p=f.offers(X)
    assert d==p==KEEP and n.mode=="watch" and n.action==X[-2] and n.pre==0
    assert f.read(X,n,A)[0]==0 and f.read(X,n,B)[0]==1
    assert n.info>0


def test_delivered_whole_program_can_overrule_its_own_optimistic_projection():
    f=study_calls()
    m=Route(f,(Practice(3,X,f.offers(X),(1,1,0,1),(12,12,13,12)),))
    assert m.pick(X,"projected")[0].mode=="watch"
    assert m.pick(X,"measured")[0]==KEEP
    assert m.pick(X,"without_natural")[0]==KEEP


def test_real_improvement_can_select_natural_and_matched_uses_the_same_first_move():
    f=study_calls()
    m=Route(f,(Practice(8,X,f.offers(X),(1,1,3,1),(13,13,13,13)),))
    o,s=m.pick(X,"measured")
    assert o.mode=="watch" and o.action==0 and s["measured"][1]==(1/3,0,1)
    assert m.pick(X,"matched")==m.pick(X,"measured")
    assert m.pick(X,"without_natural")[0]==KEEP
    assert m.pick(X,"natural_only")==m.pick(X,"measured")


def test_reaching_no_suffix_is_not_an_outcome_label():
    m=Experience()
    m.hear(Answer(4,X,0,None,2,2,None))
    assert m.freeze().offers(X)==(KEEP,KEEP,KEEP)


def test_contract_counts_every_scheduled_variant():
    c=C
    n=(len(c["zones"])*(c["ordinary_each"]+2*c["development_each"]+4*c["practice_each"]
                        +6*c["panel_each"]+7*c["held_each"])+7*c["questions"])
    assert n*c["life_count"]*len(c["worlds"])==c["max_episodes"]
    assert 14*c["max_episodes"]==c["max_steps"]

