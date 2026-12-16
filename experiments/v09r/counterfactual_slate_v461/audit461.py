"""Is a conditional process prediction about being right, or merely a changed offer? Grader only."""
from base461 import *
from report460 import loadfield
from slate461 import rows_role
def run(field,rep):
    z=loadfield(field);sel=z['audited'].astype(bool);X=z['external_audit'][sel];C=z['cert'][sel];P=z['forecast'][sel].astype('f8');act=z['actions'][sel]
    wv=z['window'][sel];wins=np.unique(wv);I=np.arange(len(X));tbl=tabread();out={};mvals=np.zeros((len(X),6,2,6))
    measures=['coverage','capture_initial','all_3_tests_same_public_token','logscore_vs_unconditional','logscore_vs_pretrial_mixture','strict_labels_log_advantage_over_wrong_sign_unconditional_per_case']
    def interval(v):
        counts=np.array([(wv==g).sum() for g in wins]);rng=np.random.default_rng(20261211461);W=rng.multinomial(len(wins),np.ones(len(wins))/len(wins),4000)
        sums=np.stack([v[wv==g].sum(0) for g in wins]);bs=(W@sums)/(W@counts)[:,None]
        return dict(zip(measures,np.column_stack((v.mean(0),np.quantile(bs,[.025,.975],axis=0).T))))
    for m in range(6):
        for s in range(2):
            exp=X[:,m,s];y=(exp[:,:,0]>0)*exp[:,:,1];ca=act[:,m,s,0,0];q,r=C[:,m,s,0],C[:,m,s,3];tok=exp[I,q,2];lab=1+np.sign(y[I,r]-y[:,1]);p0=P[I,m,s,0,tok];c=P[I,m,s,1:,tok]
            rr=np.where(r==0,np.where(q==1,3,4),np.where(q==1,0,np.where(q==r,1,2)));mix=(tbl['prior'][rr]*c).sum(-1)
            # Conditional utility via empirical independent evaluation; not inferred from the real token used to select a policy.
            true=c[I,lab];wrong=c[I,2-lab];lg=np.log(true/p0);l2=np.log(true/mix);swap=np.log(true/wrong);classwin=lab!=1
            lead=(lab==0);rival=(lab==2);L=np.log(c[:,2]/c[:,0]);correct=((L>0)&rival)|((L<0)&lead);ties=np.abs(L)<1e-10
            signvalue=np.where(ties,.5,correct.astype(float));v=mvals[:,m,s];v[:,0]=(y[:,1:].max(-1)>0);v[:,1]=y[I,ca[:,6]]>0;v[:,2]=(exp[:,1:,2]==exp[:,1:2,2]).all(-1);v[:,3]=lg;v[:,4]=l2;v[:,5]=swap
            out[f'{MODES[m%2]}/{("top3","conditional")[s]}/{SEEDS[m//2]}']=dict(cases=len(lab),strict_cases=int(classwin.sum()),lead_better=int(lead.sum()),rival_better=int(rival.sum()),
                 sign_mean_accuracy_on_lead=float(signvalue[lead].mean()) if lead.any() else None,sign_mean_accuracy_on_rival=float(signvalue[rival].mean()) if rival.any() else None,
                 correct_vs_swapped_logscore_on_strict=float(swap[classwin].mean()) if classwin.any() else None,unresolved_likelihood_ties=int((ties&classwin).sum()),
                 third_party_test_of_two_other_proposals=int((rr==2).sum()),retained_positive_at_first=int(v[:,1].sum()),offered_at_least_one_useful=int(v[:,0].sum()),
                 logscore_vs_base_groups=[float(lg[lab==i].mean()) if (lab==i).any() else None for i in range(3)])
    for mid,mode in enumerate(MODES):
        for s,nm in enumerate(('top3','conditional')):out[f'{mode}/{nm}/window_bounds']=interval(mvals[:,mid::2,s].mean(1))
        out[f'{mode}/conditional-minus-top3/window_bounds']=interval((mvals[:,mid::2,1]-mvals[:,mid::2,0]).mean(1))
    out['role_other_max_likelihood_ratio_factor_difference']=float(np.abs(tbl['ratio'][2,0]-tbl['ratio'][2,2]).max())
    p.wr(rep/'audit_prediction.json',out)
if __name__=='__main__':run(*[Path(x) for x in sys.argv[1:]])
