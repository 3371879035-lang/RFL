"""Post-result diagnosis only: where could a different admitted action have helped at the actual fee?
All futures and held trials remain evaluation-only; a hindsight best action is not knowable by the actor.
"""
from arena458 import *
from report456 import join

def inspect(out):
    z,g=join(out,'field');n=len(g);i=np.arange(n);Y=z['yb'].mean(-1);vy=z['vd'].sum(-1)>0
    by=z['by'].mean(-1)*(z['bv'].sum(-1)>0);A=z['acts'];credit=A[:,ARM.index('credit')];hold=A[:,ARM.index('credit_unread')]
    physical=[];reachable=[];received=[]
    for q in range(6):
        cash=BUD-z['prefix']-z['qfee'][:,0,q];sy=z['z'][:,0,q];b=z['seal6'][:,q];tab=z['table6'][:,q]
        u=[]
        for k in range(4):
            sent=(cash>=168)*k;deployed=sent*vy[i,sent]
            bsent=(z['wantB']>0)&(cash-z['vfee'][i,sent].sum(-1)>=168)
            u.append(Y[i,deployed]+bsent*by)
        u=np.stack(u,1);delta=u-u[i,b,None]
        physical.append(delta.max(-1)>0)
        reachable.append((delta[i[:,None],tab]>0).any(1))
        received.append(delta[i,tab[i,sy]]>0)
    room,table,real=(np.stack(s,1).any(1) for s in (physical,reachable,received))
    assert (room>=table).all() and (table>=real).all() and int(real.sum())==p.rd(out/'results.json')['opportunity_audit']['any_positive']
    apos=(Y*vy>0).any(1)
    def describe(mask):
        return dict(settings=int(mask.sum()),streams=len(np.unique(z['roots'][mask,0])),positive_A=int((apos&mask).sum()))
    def outcome(rr):return Y[i,rr[:,5]]+(rr[:,9]>0)*by
    delta=outcome(credit)-outcome(hold);examples=[]
    for j in np.flatnonzero(delta!=0):
        q=int(credit[j,1]);sym=int(credit[j,12]);examples.append(dict(root=int(z['roots'][j,0]),switch=int(z['switch'][j]),
          question=list(w.Q[q]),actual_token=sym,process=int(sym//5),comparison=int(sym%5-2),fee=int(credit[j,6]),
          nomination_sealed_read=[int(hold[j,3]),int(credit[j,3])],A_deployed=[int(hold[j,5]),int(credit[j,5])],
          A_checks_read=z['vd'][j,credit[j,4]].tolist(),A_checks_sealed=z['vd'][j,hold[j,4]].tolist(),
          A_relative_outcome_sum32=[int(z['yb'][j,rr[j,5]].sum()) for rr in (hold,credit)],
          B_deployed=[int(hold[j,9]),int(credit[j,9])],B_relative_outcome_sum32=[int((rr[j,9]>0)*z['by'][j].sum()) for rr in (hold,credit)],
          actual_spend=[int(hold[j,11]),int(credit[j,11])]))
    summary=dict(type='Post hoc descriptive, same real fee and same 4 native checks; never fed back to policy or used to select a new checkpoint.',
       total=n,stages=dict(some_admissible_action_better_than_same_fee_sealed=describe(room),some_prospective_response_reaches_better_action=describe(table),
                            an_observed_response_reaches_better_action=describe(real)),
       losses=dict(no_hindsight_room=describe(~room),room_but_better_never_in_locked_answers=describe(room&~table),
                   in_locked_answers_but_no_actual_receipt_selects_it=describe(table&~real)),
       actual_nonzero_cases=examples)
    p.wr(out/'reader_gap.json',summary)
    print(p.enc(summary),flush=True)
if __name__=='__main__':
    import sys
    inspect(Path(sys.argv[1]).resolve())
