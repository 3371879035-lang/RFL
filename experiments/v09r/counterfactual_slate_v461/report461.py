from base461 import *
from report460 import loadfield,props,MEAS,inspect_receipt
import csv
ARMS=old.ARMS;J=old.J
NETS=6;MENUS=('top3','conditional')
def summarize(field,rep):
    rep.mkdir();z=loadfield(field);G=p.rd(field/'complete.json')['windows'];n=len(z['roots']);e=np.arange(n);g=z['window'];A=z['actions'];fc=z['forecast'];cert=z['cert'];audit=z['audited'].astype(bool);SL=z['slate_ids']
    cell=np.stack([np.stack([np.stack([props(z,m,s,a) for a in range(len(ARMS))],1) for s in range(2)],1) for m in range(NETS)],1)
    assert len(np.unique(g))==G and np.array_equal(SL[:,:,0,0],SL[:,:,1,0])
    assert np.allclose(fc.sum(-1),1,atol=1e-6) and np.array_equal(A[:,:,0,4,0,:3],A[:,:,1,4,0,:3])
    rng=np.random.default_rng(20261211461);mult=rng.multinomial(G,[1/G]*G,4000);cnt=np.bincount(g,minlength=G);den=mult@cnt
    def ci(v):
        sums=np.stack([v[g==j].sum(0) for j in range(G)]);q=(mult@sums)/den[:,None]
        return dict(zip(MEAS,np.column_stack((v.mean(0),np.quantile(q,[.025,.975],axis=0).T))))
    means={};contr={};per_seed={};reg={};reads={};mech={};diag={};info={};subset={}
    def record(key,t):
        v=t.mean(1);contr[key]=ci(v);per_seed[key]=[dict(zip(MEAS,x)) for x in t.mean(0)];reg[key]={str(k):dict(zip(MEAS,v[z['switch']==k].mean(0))) for k in (0,1)}
    for mid,mode in enumerate(MODES):
        c=cell[:,mid::2];aridx={k:i for i,k in enumerate(ARMS)};dd=c[:,:,1]-c[:,:,0]
        for a,name in enumerate(ARMS):record(mode+'/conditional-top3/'+name,dd[:,:,a])
        for name in ('one','adaptive'):
            a=aridx[name];b=aridx[name+'_sealed'];record(mode+'/incremental_receipt/'+name,dd[:,:,a]-dd[:,:,b])
        for s,src in enumerate(MENUS):
            for a,name in enumerate(ARMS):means[f'{mode}/{src}/{name}']=dict(zip(MEAS,c[:,:,s,a].mean((0,1))))
            for name,other in [('adaptive','adaptive_sealed'),('one','one_sealed'),('one','ordinary'),('adaptive','ordinary'),('ordinary','direct')]:
                record(f'{mode}/{src}/{name}-{other}',c[:,:,s,aridx[name]]-c[:,:,s,aridx[other]])
            for name in ('adaptive','one'):
                a=aridx[name];b=aridx[name+'_sealed']
                reads[f'{mode}/{src}/{name}']=[inspect_receipt(z,cell,m,s,a,b) for m in range(mid,6,2)]
            idset=np.sort(SL[:,mid::2,0],axis=-1)!=np.sort(SL[:,mid::2,s],axis=-1)
            pg=z['pginfo'][:,mid::2,s]
            info[mode+'/'+src]=dict(second_differs_from_top3=float((SL[:,mid::2,s,1]!=SL[:,mid::2,0,1]).mean()),
                third_differs_from_top3=float((SL[:,mid::2,s,2]!=SL[:,mid::2,0,2]).mean()),different_orderless_menu=float(idset.any(-1).mean()),
                two_edit_fraction=(pg[:,:,:,0]==2).mean(),outside_old_wide=pg[:,:,:,2].mean())
            mech[mode+'/'+src]=[];diag[mode+'/'+src]=[]
            for m in range(mid,6,2):
                cc=cert[:,m,s];rival=cc[:,3];q=cc[:,0];a=A[:,m,s,0,0];b=A[:,m,s,1,0];one=A[:,m,s,2,0];oneb=A[:,m,s,3,0]
                assert np.array_equal(one[:,[J['q'],J['token'],J['probe_fee']]],oneb[:,[J['q'],J['token'],J['probe_fee']]]) and np.array_equal(one[:,0],q)
                assert np.array_equal(a[:,[J['q'],J['token'],J['probe_fee']]],b[:,[J['q'],J['token'],J['probe_fee']]])
                asked=a[:,0]>0;gated=asked&(cc[:,6]>0);zz=z['future'][:,m,s]
                change=a[:,J['deployed']]!=b[:,J['deployed']];dy=zz[e,a[:,J['deployed']]].sum(-1)-zz[e,b[:,J['deployed']]].sum(-1)
                cur=a[:,J['nom']];seal=b[:,J['nom']]
                mech[mode+'/'+src].append(dict(total=n,questions_bought=int(asked.sum()),predeclared_directional_branch_and_asked=int((asked&(cc[:,4]>0)).sum()),
                  some_result_would_switch_at_actual_fee=int((asked&(cc[:,7]>0)).sum()),nomination_changed=int((cur!=seal).sum()),
                  initial_decisions_differ=int(change.sum()),initial_gain=int((dy>0).sum()),initial_harm=int((dy<0).sum()),
                  realised_declared_rival_triggers=int(gated.sum()),triggers_sent_other_than_F=int((gated&(cur!=0)).sum()),triggers_adopted_new_non_F=int((gated&(cur!=0)&(a[:,J['deployed']]==cur)).sum()),
                  triggers_helped=int((gated&(dy>0)).sum()),triggers_harmed=int((gated&(dy<0)).sum()),
                  triggers_preserved_F=int((gated&(cur==0)).sum()),trigger_rejected_or_same_ordinary_utility=int((gated&(dy==0)).sum()),
                  lead_to_rival_on_receipt=int((asked&(seal==1)&(cur!=1)).sum())))
                ix=np.where(audit)[0];X=z['external_audit'][ix,m,s];N=len(ix);ii=np.arange(N);gate=(X[:,:,0]>0);val=gate*X[:,:,1]
                lab=(1+np.sign(val[ii,rival[ix]]-val[:,1])).astype(int);tok=X[ii,q[ix],2];assert np.array_equal(tok,one[ix,J['token']])
                pp=fc[ix,m,s].astype(float);base=pp[ii,0,tok];cond=pp[ii,lab+1,tok];epscore=np.log(np.maximum(cond,1e-30))-np.log(np.maximum(base,1e-30))
                ll=np.log(pp[ii,3,tok])-np.log(pp[ii,1,tok]);rev=cc[ix,6].astype(bool)
                ds={}
                for k,nm in enumerate(('lead_better','equal','rival_better')):
                    inc=lab==k;ds[nm]=dict(n=int(inc.sum()),logscore_vs_unconditional=float(epscore[inc].mean()) if inc.any() else None,
                        receipts_point_to_rival=int(((ll>0)&inc).sum()),receipts_point_to_lead=int(((ll<0)&inc).sum()),
                        declared_trigger_realized=int((rev&inc).sum()))
                hist=np.bincount((val[:,1:]>0).sum(-1),minlength=4)
                diag[mode+'/'+src].append(dict(audited=N,covered=int((val[:,1:].max(-1)>0).sum()),beneficial_slot_count=int((val[:,1:]>0).sum()),hist0to3=hist,
                  all_three_same_token=int((X[:,1:,2]==X[:,1:2,2]).all(1).sum()),strict_leader_inferior_to_some_alternative=int((val.max(1)>val[:,1]).sum()),
                  honest_forecast_logscore_gain_nats_per_case=float(epscore.mean()),logscore_sum=float(epscore.sum()),conditions=ds,
                  labels_used='future total over 32 after positive sum of four whole checks; F=0; prospective rival fixed even if no change is expected'))
        ips=np.where(audit)[0];per=[]
        for m in range(mid,6,2):
            x=z['external_audit'][ips,m];y=((x[:,:,:,0]>0)*x[:,:,:,1])[:,:,1:];good=y.max(-1)>0
            per.append(dict(n=len(ips),both=np.sum(good[:,0]&good[:,1]),old_only=np.sum(good[:,0]&~good[:,1]),new_only=np.sum(~good[:,0]&good[:,1]),neither=np.sum(~good[:,0]&~good[:,1])))
        subset[mode]=per
    # Step-indexed terminal effects are not assumed to be permanent or monotone.
    curves=np.zeros((4,2,926));paths=((0,0),(1,0),(1,1),(1,4))
    for k,(s,a) in enumerate(paths):
        for m in (0,2,4):
            acts=A[:,m,s,a];C=acts[:,:,-1];y=np.stack([z['future'][e,m,s,acts[:,j,6]].mean(1) for j in range(3)],1);d=np.diff(np.column_stack((np.zeros(n),y)),axis=1)
            for j in range(3):np.add.at(curves[k,0],C[:,j],d[:,j])
            hit=np.where(np.logical_and.accumulate((y>=1/32)[:,::-1],axis=1)[:,::-1],C,925).min(1);np.add.at(curves[k,1],hit[hit<925],1)
    curves=np.cumsum(curves,axis=2)[:,:,:925]/(3*n);curves[:,0]*=1000;curves[:,1]*=100
    for k,(s,a) in enumerate(paths):
        v=means[f'paired/{MENUS[s]}/{ARMS[a]}'];assert np.isclose(curves[k,0].mean(),v['A_area']) and np.isclose(curves[k,1,-1],100*v['reached'])
    with (rep/'common_steps.csv').open('x',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['actual_steps']+[f'{MENUS[s]}_{ARMS[a]}_{k}' for s,a in paths for k in ('external_effect_x1000','sustained_pct')])
        for t in range(925):wr.writerow([t,*curves[:,:,t].ravel()])
    out=dict(study=p.rd(field/'complete.json'),measure=MEAS,units='external effect and time-axis area x1000; time in charged real steps; failure count per 24',mean=means,
             contrast=contr,seed=per_seed,regime=reg,receipt=reads,mechanism=mech,prospective_audit=diag,paired_audit_coverage=subset,slate=info,
             field_weights=SHA,calibration_training_roots=p.rd(ROOT461/'training_likelihood.json')['roots'],A_root_count=len(np.unique(z['roots'][:,0])),grammar_mean=float(z['grammar'].mean()))
    p.wr(rep/'results.json',out)
    with (rep/'arm_means.csv').open('x',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['loss','menu','arm',*MEAS])
        for k,v in means.items():wr.writerow([*k.split('/'),*[v[x] for x in MEAS]])
    with (rep/'paired_comparisons.csv').open('x',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f);wr.writerow(['contrast','measure','estimate','window_95_lo','window_95_hi'])
        for k,ds in contr.items():
            for nm,row in ds.items():wr.writerow([k,nm,*row])
    return z,cell
if __name__=='__main__':summarize(*[Path(a).resolve() for a in sys.argv[1:]])
