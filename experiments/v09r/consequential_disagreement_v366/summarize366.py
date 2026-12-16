from pathlib import Path
import csv,json
from collections import defaultdict
import numpy as np
from scipy.stats import rankdata
D=Path(__file__).resolve().parent/'run1'/'report';FIT=D.parent/'fit'
def table(name):
    strings={'k','method','rule','when','stage','left','right'}
    floats={'m','mu','old_m','old_mu','prob'}
    with (D/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return [{k:(val if k in strings else float(val) if k in floats else int(val)) for k,val in r.items()} for r in csv.DictReader(f)]
def group(data,by):
    out=defaultdict(list)
    for r in data:out[tuple(r[k] for k in by)].append(r)
    return out
def sums(rows,fields):return {f:sum(r[f] for r in rows) for f in fields.split()}
def dump(name,data):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def auc(q,y):
    n=int(y.sum());neg=len(y)-n
    if not n*neg:return 0.,0
    return (rankdata(q)[y].sum()-n*(n+1)/2),n*neg
def calibration(rows,baseline):
    out=[]
    for scope,rx in [('union',[v for v in rows if v['inU'] or v['inT']]),('U',[v for v in rows if v['inU']]),('T',[v for v in rows if v['inT']]),
                     ('all-agree sentinel',[v for v in rows if not v['inT'] and not v['inU'] and v['consensus']])]:
        for family in ('new','old','training_rate'):
            names=('m','mu') if family=='new' else ('old_m','old_mu');q=np.array([baseline[r['source']][0] if family=='training_rate' else r[names[0]] for r in rx])
            mu=np.array([baseline[r['source']][1] if family=='training_rate' else r[names[1]] for r in rx]);u=np.array([r['u'] for r in rx]);y=u!=0
            n,d=auc(q,y);wn=0.;wd=0;hi=[];lo=[]
            for ids in group(list(dict(r,i=i) for i,r in enumerate(rx)),['source','bout']).values():
                ii=np.array([v['i'] for v in ids]);h,b=auc(q[ii],y[ii]);wn+=h;wd+=b
                m=len(ii)//4
                if m and family!='training_rate':
                    jj=ii[np.argsort(q[ii],kind='stable')];lo.extend(jj[:m]);hi.extend(jj[-m:])
            out.append(dict(pool=scope,model=family,n=len(rx),hits=int(y.sum()),rate=float(y.mean()),mean_p=float(q.mean()),auc=float(n/d) if d else None,
               within_bout_auc=float(wn/wd) if wd else None,brier=float(np.mean((q-y)**2)),signed_mse=float(np.mean((mu-u)**2)),
               high_n=len(hi),high_hits=int(y[hi].sum()) if hi else 0,low_n=len(lo),low_hits=int(y[lo].sum()) if lo else 0))
    return out
def main():
    P,Q,T,S,Y,B=[table(k) for k in ('policies','questions','confirmations','calibration','comparisons','base')]
    assert len(Q)==64*2*6*18 and len(T)==64*2*(6*2+1)*2
    prior={}
    for i in range(8):
        datum=[]
        for j in range(8):
            if i!=j:
                with np.load(FIT/f'{j}_facts.npz') as z:datum.append(z['u'])
        v=np.concatenate(datum);prior[i]=[float(np.mean(v!=0)),float(v.mean())]
    dump('prediction',calibration(S,prior))
    confirmations=group(T,['k','method','rule','when']);summ=[]
    for key,rows in group(P,['k','method','rule','when','stage']).items():
        d=dict(zip(['k','method','rule','when','stage'],key));cs=confirmations.get(key[:-1],[]) if key[-1]=='confirmed' else []
        d.update(sums(rows,'tasks queries practice_steps improved worse vsG vsZ different timely intact both route_steps'))
        d.update(non_G=sum(r['which']!=0 for r in rows),scouting_steps=len(rows)*1800,
                 confirmation_steps=sum(r['pair_steps'] for r in cs),confirmation_episodes=sum(r['pair_episodes'] for r in cs),
                 confirm_gain=sum(r['vsG'] for r in cs),proposed_non_G_in_confirm=sum(r['proposed']!=0 for r in cs),
                 confirm_better=sum(r['vsG']>0 for r in cs),confirm_worse=sum(r['vsG']<0 for r in cs),confirm_tie=sum(r['vsG']==0 for r in cs))
        d['pre_blind_steps']=d['scouting_steps']+d['practice_steps']+d['confirmation_steps'];summ.append(d)
    dump('whole',summ);dump('baselines',[dict(k=k[0],**sums(v,'tasks vsZ timely intact both route_steps')) for k,v in group(B,['k']).items()])
    ev=[]
    for (k,m),z in group(Q,['k','method']).items():
        ev.append(dict(k=k,method=m,q=len(z),**sums(z,'disputed useful cost same_active same_consequence'),pos=sum(r['u']==1 and r['disputed'] for r in z),
            neg=sum(r['u']==-1 and r['disputed'] for r in z),nonnull=sum(r['u']!=0 for r in z),mean_p=sum(r['m'] for r in z)/len(z),
            can_choose_disputes=sum(r['disputed_options']>=2 for r in z),moved_between_readouts=sum(r['different_readout'] for r in z)))
    dump('evidence',ev);paired=[]
    for keys,z in group(Y,['k','when','stage','left','right']).items():
        by=[sum(v['net'] for v in z if v['source']==i) for i in range(8)]
        paired.append(dict(**dict(zip(['k','when','stage','left','right'],keys)),**sums(z,'net changed better worse same_policy'),source_wins=sum(n>0 for n in by),
            ties=by.count(0),losses=sum(n<0 for n in by),source_nets=' '.join(map(str,by))))
    dump('paired',paired)
    res=[]
    for (k,w,st),rows in group(P,['k','when','stage']).items():
        if w not in ('n18','s320'):continue
        m={(v['source'],v['bout'],v['method'],v['rule']):v for v in rows}
        for a in ['random','dispute','active','misbound','consequence']:
            cond=[]
            for i in range(8):
                for b in range(8):
                    r=m[i,b,a,'residual'];o=m[i,b,a,'observed'];prior=m[i,b,'prior','forecast']
                    if r['which']!=prior['which']:cond.append(r['vsG']-prior['vsG'])
            res.append(dict(k=k,when=w,stage=st,method=a,bouts=64,changed_vs_forecast=len(cond),better_bouts=sum(v>0 for v in cond),
                      worse_bouts=sum(v<0 for v in cond),net_vs_forecast=sum(cond)))
    dump('practice_vs_forecast',res)
if __name__=='__main__':main()
