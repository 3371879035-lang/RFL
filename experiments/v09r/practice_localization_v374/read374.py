"""Read sealed proposals, actual actions and route receipts; never pick a policy on blind data."""
from pathlib import Path
import csv,json,sys,gzip
from collections import Counter,defaultdict
import numpy as np
E=Path(__file__).resolve().parent;sys.path.insert(0,str(E.parent/'test_abstention_v373'))
from read373 import signed,load,read,save
R=E/'run1';C=read(E/'contract.json');O=R/'report'
def propose(s,allowed,cur):
    v=max(s[j] for j in allowed);return min((j for j in allowed if abs(s[j]-v)<1e-8),key=lambda j:((j^cur).bit_count(),j))
def audit(p,ispractice):
    f=load(p/'before.npz');raw=load(p/'raw.npz');a=load(p/'actions.npz');idx=raw['rows'];s=a['notice'];m=read(p/'done.json')
    assert np.array_equal(np.flatnonzero(s>=3),np.flatnonzero(f['union_query'])) and np.array_equal(idx,np.flatnonzero(f['union_pair']))
    assert np.array_equal(signed(raw['z0'],raw['z1'],f['goal'][idx]),raw['y'])
    # Check chosen practice routes against chronological logs instead of treating candidates' modeled outcomes as data.
    roots={int(v):j for j,v in enumerate(f['root'][idx])};z=np.full((len(idx),2),-1);n=z.copy()
    with gzip.open(p/'routes.jsonl.gz','rt',encoding='utf8') as g:
        for line in g:
            t=json.loads(line)
            if t['ev']!='path' or t['r'] not in roots:continue
            j=roots[t['r']];col=int(t['slot'] is not None);assert z[j,col]<0
            z[j,col]=t['z'];n[j,col]=len(t['tr'])
    assert np.array_equal(z,np.column_stack((raw['z0'],raw['z1']))) and np.array_equal(n,np.column_stack((raw['n0'],raw['n1'])))
    y=np.zeros(len(s),int);y[idx]=raw['y'];return f,a,y,m,raw
def main():
    assert read(R/'exit.json')['complete'];O.mkdir()
    pr=defaultdict(Counter);ad=defaultdict(Counter);blind=defaultdict(Counter);by=[];wins=[];paths=[];pc=Counter();bc=Counter()
    for i in C['sources']:
        dr=R/str(i);ks=C['histories'];acc={k:np.zeros(8) for k in ks};prev={k:{a:0 for a in ('whole','loc')} for k in ks}
        for w in range(C['waves']):
            f,a,y,m,raw=audit(dr/f'{w:02}_practice',True);pc.update(m['physical']);dec=read(dr/f'{w:02}_decision.json');assert prev==dec['before']
            for k in ks:
                ix=f[k+'_paid_cases'];t=f[k+'_tables'];q=f[k+'_gates'];D=np.flatnonzero(np.any(t!=t[0],axis=(0,2)))
                assert len(ix)==min(C['practice_limit'],len(D)) and np.all(np.isin(ix,D)) and len(set(ix.tolist()))==len(ix)
                msg=a['notice'][ix];rep=t[:,ix,np.maximum(msg-3,0)].astype(int);assert np.array_equal(rep,a[k])
                gg=(rep-rep[:1])@y[ix];sv=m['stats'][k];assert np.array_equal(gg,sv['observed_signed_advantage'])
                fees=q.sum(1);v0=acc[k].copy();acc[k]+=40*gg*(len(D)/len(ix) if len(ix) else 0)-(fees[np.arange(8)>>2]-fees[0])
                assert np.allclose(acc[k],sv['cumulative_ticks'],rtol=0,atol=1e-7)
                pr[k].update(sampled=len(ix),possible=len(D),read=sv['notices'],signed_nonzero=int((y[ix]!=0).sum()),action_changed_if_using_some_proposal=int((rep!=rep[0]).any(axis=0).sum()))
                for lab in ('whole','loc'):
                    H=(0,7) if lab=='whole' else range(8);cur=prev[k][lab];answer=propose(acc[k],H,cur);assert answer==dec['proposed'][k][lab]
                    ad[k+'/'+lab].update(changed_proposal_due_to_fresh_practice=int(answer!=propose(v0,H,cur)),changed_vs_incumbent=int(cur!=answer),mixed_proposed=int(answer not in (0,7)))
            f,a,y,m,raw=audit(dr/f'{w:02}_trial',False);pc.update(m['physical']);plans=read(dr/f'{w:02}_trial/proposals_sealed.json')
            for k in ks:
                for lab in ('whole','loc'):
                    old=prev[k][lab];cand=dec['proposed'][k][lab];assert old==plans[k][lab] and cand==plans[k][lab+'_proposal']
                    ch=m['stats'][k];ticks=ch[lab+'_proposal']['ticks']-ch[lab]['ticks']
                    gross=int((a[k+'_'+lab+'_proposal']-a[k+'_'+lab])@y);fees=ch[lab+'_proposal']['reads']-ch[lab]['reads'];assert ticks==40*gross-fees
                    if ticks>0:prev[k][lab]=cand
                    ad[k+'/'+lab].update(adopted=int(ticks>0),mixed_adopted=int(ticks>0 and cand not in (0,7)),mixed_adopted_positive_action=int(ticks>0 and gross>0 and cand not in (0,7)),distinct_tied=int(ticks==0 and cand!=old),distinct_negative=int(ticks<0))
                    if cand!=old:paths.append(dict(source=i,k=k,wave=w,role=lab,previous=old,proposal=cand,retained=prev[k][lab],whole_trial_gross=gross,whole_trial_extra_fees_in_ticks=fees,whole_trial_net_ticks=ticks,practice_estimate_advantage_ticks=(acc[k][cand]-acc[k][old])))
            assert prev==dec['after']
        assert prev==read(dr/'frozen.json')
        subtotal=defaultdict(Counter)
        for j in range(C['blind_panels']):
            f,a,y,m,raw=audit(dr/f'{j:02}_blind',False);bc.update(m['physical'])
            for k in ks:
                q=f[k+'_gates'];t=f[k+'_tables'];s=a['notice'];at=np.arange(len(y));p={'old':0,'full':7,**prev[k]}
                for target,ref in [('full','old'),('whole','old'),('loc','old'),('loc','whole')]:
                    n=p[target];h=p[ref];x=a[k+'_'+target];b=a[k+'_'+ref]
                    assert np.array_equal(x,t[n,at,np.maximum(s-3,0)]) and np.array_equal(b,t[h,at,np.maximum(s-3,0)])
                    gain=(x-b)*y;more=int(q[n>>2].sum()-q[h>>2].sum());ticks=int(40*gain.sum()-more)
                    assert ticks==m['stats'][k][target]['ticks']-m['stats'][k][ref]['ticks']
                    rec=dict(ordinary=m['physical']['opened'],eligible=len(y),reads=int(q[n>>2].sum()),extra_reads=more,changed_action=int((x!=b).sum()),better=int((gain>0).sum()),worse=int((gain<0).sum()),ticks=ticks)
                    key=k+'/'+target+'-'+ref;blind[key].update(rec);subtotal[key].update(rec)
                    if target=='loc' and ref=='whole':
                        for sign in (1,-1):
                            loc=np.flatnonzero(gain==sign)
                            if len(loc) and not any(z['k']==k and z['source']==i and z['sign']==sign for z in wins):
                                r=int(loc[0]);wins.append(dict(k=k,source=i,sign=sign,root=int(f['root'][r]),whole=h,loc=n,action_oldwhole=int(b[r]),action_localized=int(x[r]),read_oldwhole=bool(q[h>>2,r]),read_localized=bool(q[n>>2,r]),two_terminal=[int(raw['z0'][r]),int(raw['z1'][r])]))
        for k in ks:by.append(dict(source=i,k=k,whole=prev[k]['whole'],loc=prev[k]['loc'],vs_old_ticks=subtotal[k+'/loc-old']['ticks'],vs_whole_ticks=subtotal[k+'/loc-whole']['ticks']))
    e=read(R/'exit.json');assert pc==Counter(e['training']) and bc==Counter(e['blind'])
    save(O/'summary.json',dict(training=pc,blind_physical=bc,practice=pr,adoption=ad,blind=blind,source=by,changed_proposals=paths,witnesses=wins))
if __name__=='__main__':main()
