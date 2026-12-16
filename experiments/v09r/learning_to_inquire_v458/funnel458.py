"""Post-freeze branch accounting only. All six receipts/grades are already physical and sealed during action choice."""
from arena458 import *
from report456 import join,bounds
def run(out):
    z,g=join(out,'field');I=np.arange(len(g));n=len(I);sig=z['z'][:,0];fees=z['qfee'][:,0];y=z['yb'].mean(-1)
    vd=z['vd'].sum(-1)>0;vf=z['vfee'].sum(-1);bv=z['bv'].sum(-1)>0;by=z['by'].mean(-1);valid=z['full_queue'].astype(bool)
    def outcome(nom,fee):
        bal=BUD-z['prefix']-fee;s=np.where(bal>=168,nom,0);a=s*vd[I,s];bs=z['wantB'].astype(bool)&(bal-vf[I,s]>=168)
        dep=bs&bv;v=500*(y[I,a]+dep*by)
        return s,a,dep,v
    l=[];sens=[];nomchg=[];sendchg=[];depchg=[]
    for q in range(6):
        tab=z['table6'][:,q];u=z['seal6'][:,q];a=tab[I,sig[:,q]];r=outcome(a,fees[:,q]);m0=outcome(u,fees[:,q])
        l.append(r[-1]-m0[-1]);sens.append((tab!=u[:,None]).any(-1));nomchg.append(a!=u);sendchg.append(r[0]!=m0[0]);depchg.append((r[1]!=m0[1])|(r[2]!=m0[2]))
    a=np.stack(l,1);rows=[('any_possible_receipt_would_change_from_sealed',sens),('observed_receipt_changes_nomination',nomchg),('changes_actual_submission',sendchg),('changes_real_deployment',depchg)]
    funnel={}
    for k,v in rows:
        b=np.stack(v,1);funnel[k]={'branches':int(b.sum()),'settings':int(b.any(1).sum())}
    for k,b in [('higher_external_outcome',a>0),('lower_external_outcome',a<0)]:
        funnel[k]={'branches':int(b.sum()),'settings':int(b.any(1).sum())}
    # Upper bound is hindsight under a specific frozen decision table, not an attainable policy.
    anypos=(a>0).any(1);anyneg=(a<0).any(1);possible=(vd&(y>0)).any(-1)
    additional={}
    for method in ('credit','old','masked','slot_credit','slot_old','slot_masked','slot_oldplace_newq','slot_newplace_oldq'):
        M=z['acts'][:,ARM.index(method)];q=M[:,1].astype(int);ok=(q>=0);include=valid if method.startswith('slot_') else np.ones(n,bool)
        iv=I[ok&include];chosen=np.zeros(n,'f8');chosen[iv]=a[iv,q[iv]]
        additional[method]=dict(possible_information_sites=int((include&anypos).sum()),missed_by_not_asking=int((include&anypos&~ok).sum()),
               asked_there_but_chose_nongaining_question=int((include&anypos&ok&(chosen<=0)).sum()),
               realized_gaining_question=int((include&(chosen>0)).sum()),realized_harmful_question=int((include&(chosen<0)).sum()),
               bad_without_any_good_option=int((include&(chosen<0)&~anypos).sum()))
    pp={}
    for a0,b0 in [('credit','old'),('slot_credit','slot_old'),('credit','masked'),('credit','ordinary')]:
        inc=valid if a0.startswith('slot_') else np.ones(n,bool)
        def v(k):
            rr=z['acts'][:,ARM.index(k)];return 500*(y[I,rr[:,5].clip(min=0)]+(rr[:,9]>0)*by)
        reading=(v(a0)-v(a0+'_unread'))-(v(b0)-v(b0+'_unread'))
        sealed=v(a0+'_unread')-v(b0+'_unread');whole=v(a0)-v(b0)
        assert np.array_equal((reading+sealed)[inc],whole[inc])
        pp[a0+' - '+b0]=dict(total=bounds(whole[inc],g[inc]),reading_only=bounds(reading[inc],g[inc]),paid_without_reading=bounds(sealed[inc],g[inc]))
    choice_overlap={}
    for pair in [('credit','old'),('slot_credit','slot_old'),('credit','masked')]:
        l,r=pair;aa=z['acts'][:,ARM.index(l)];bb=z['acts'][:,ARM.index(r)];inc=valid if l.startswith('slot_') else np.ones(n,bool)
        q1,q0=aa[:,1].astype(int),bb[:,1].astype(int)
        eq=inc&(q1==q0);assert np.array_equal(aa[eq],bb[eq])
        ch={}
        for name,mask in [('only_new',(q1>=0)&(q0<0)),('only_other',(q0>=0)&(q1<0)),('both_different',(q1>=0)&(q0>=0)&(q1!=q0)),('both_same',(q1>=0)&(q1==q0)),('neither',(q1<0)&(q0<0))]:
            mask=inc&mask;res={'n':int(mask.sum())}
            for suffix,qs in [('new',q1),('other',q0)]:
                ix=I[mask&(qs>=0)];vv=a[ix,qs[ix]]
                res[suffix+'_read_better_worse']=[int((vv>0).sum()),int((vv<0).sum())]
            ch[name]=res
        choice_overlap[l+' vs '+r]=ch
    rec=dict(settings=n,branches=6*n,paths=funnel,any_valuable=additional,accounting=pp,choice_overlap=choice_overlap,
               intersection=dict(positive_A_and_useful_question=int((possible&anypos).sum()),positive_A_but_no_useful_question=int((possible&~anypos).sum()),
               no_positive_A_but_useful_question=int((~possible&anypos).sum()),neither=int((~possible&~anypos).sum()),both_better_and_worse_questions=int((anypos&anyneg).sum())))
    p.wr(out/'funnel.json',rec)
    print(p.enc(rec),flush=True)
if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]).resolve())
