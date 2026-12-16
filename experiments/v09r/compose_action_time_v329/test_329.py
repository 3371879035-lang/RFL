
from run_329 import C, MODES, jobs, restore
from rfl_compound_feedback_v329 import Bank, Book, CommonBook, Fact, Family, Question, propose, repairs
from rfl_own_choice_feedback_v328 import Frame, Site


def f(root,t,heat=0):
    o=Site(root,1,(0,0,3),(1,0,3),0)
    q=Site(root,t,(t-1,heat,3),(t,heat,3),0)
    return Frame(o,q)


def four(i,earlier_heat,joint,t=3,u=6,native=1):
    a,b=f(i,t,earlier_heat),f(i,u)
    rows=tuple(Fact(Question(q,x),native,y,(14,14)) for q,x,y in (
        (a,1,0),(a,2,0),(b,1,0),(b,2,joint)))
    return Family(*rows)


def test_nonrepair_can_be_refuted_by_only_the_joint_cell():
    x=four(1,0,3,native=0)
    assert not repairs(x.action,x.taken) and not repairs(x.time,x.taken)
    assert repairs(x.joined,x.taken) and x.interaction==1


def test_extra_time_and_action_are_compared_to_an_untried_single_axis():
    x=four(1,0,3)
    a,b=x.taken.q.frame,x.time.q.frame
    done=[x.action.q,x.time.q]
    pair=propose(x.taken,x.action,x.time,(a,b),done,CommonBook({}),(0,1,2,3))
    assert pair==(x.joined.q,Question(a,3))
    assert propose(x.taken,x.action,x.time,(a,b),(*done,Question(a,3)),CommonBook({}),(0,1,2,3)) is None


def test_actual_anchor_changes_only_relative_weight_on_the_same_answers():
    rows=(four(1,0,3),four(2,8,0))
    b=Bank([r.joined for r in rows],rows)
    q=Question(f(3,6),2)
    p,shift=b.weights(q,(f(3,3),),True)
    w,_=b.weights(q,(),False)
    assert abs(float(p.sum()-w.sum()))<1e-12 and p[0]>p[1] and shift>0
    z=Book({(6,0,3):[0,50,0,0]},(),(),rows)
    assert abs(z.value(q,(f(3,3),),"flat")[0])<1e-12
    assert z.value(q,(f(3,3),),"linked")[0]>0
    assert z.value(q,(f(3,3,8),),"linked")[0]<0


def test_earlier_target_is_not_linked_to_the_source_future():
    j=(four(1,0,3,t=8,u=6),four(2,8,0))
    b=Bank([r.joined for r in j],j)
    q=Question(f(3,6),2)
    w,_=b.weights(q,(),False)
    z,s=b.weights(q,(f(3,8),),True)
    assert (z==w).all() and s==0
    z,s=b.weights(q,(f(3,3),),True)
    assert z[0]==w[0]


def test_restore_v328_real_installed_controller_and_scope():
    i,_,*args=jobs()[0]
    _,plan,tag,_,_,_,_,raw,stages=restore(i,*args)
    assert tag==raw["final"]=="32857000:0:veto" and plan.prior.layers
    assert stages[0]["token"]!=tag and stages[1]["token"]==tag


def test_budget_counts_both_archive_and_fresh_paid_branches():
    z=len(C["zones"])
    per=z*(C["ordinary_each"]+2*C["probe_each"]+2*C["self_each"]+
           (1+len(MODES))*C["panel_each"]+(2+len(MODES))*C["held_each"])
    per+=4*C["questions_each_wave"]
    assert C["archive_extra_cap"]==2*C["archive_candidates"]
    assert C["max_episodes"]==C["archive_extra_cap"]+per*C["life_count"]*len(C["worlds"])
    assert C["max_steps"]==14*C["max_episodes"]
