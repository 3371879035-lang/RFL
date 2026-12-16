"""Fixed frozen-panel learning curves and diagnostic evidence channels. Does not train on frozen outcomes, change a strategy or run a simulator."""
import json,os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import inquiry385_fixed as iq
from audit385 import E,AR,K,js,save,delta,stats,eq
def work(i):
    r=E/'run2';d=r/str(i);fin=js(r/'train_end.json');cfg=js(r/'start.json')['cfg'];rr=js(r/'report'/f'{i}.json');nw=fin['waves'];f=js(d/'frozen385.json')['library'];tables=defaultdict(Counter);sums=defaultdict(list)
    snaps={'0':{key:[] for key in f},**{p:js(d/f'practice_at_{p}s.json') for p in fin['checkpoints']},'final':f};sample=defaultdict(lambda:np.zeros((3,2,3),int))
    for j in range(nw//cfg['epoch']*cfg['epoch']):
        p=d/f'{j:03}_practice';ei=j//cfg['epoch']
        with np.load(p/'predictions_before_outcomes.npz') as p0,np.load(p/'terminal.npz') as p1:
            for k in K:
                name=k+'_group_';a=p0[name+'a'];pairs=p0[name+'pair'];v=p1[name+'y'];s=p1[name+'scope'];half=(len(s)+1)//2
                for L in range(4):
                    m=(a==L)&(s>=0);rows=np.arange(len(s));ct=sample[k,ei,L]
                    for typ,use in enumerate([m&(rows<half),m&(rows>=half),m&(pairs>=0)]):np.add.at(ct[typ],(s[use],v[use]+1),1)
    for j in range(cfg['blind_panels']):
        p=d/f'{j:03}_blind'
        with np.load(p/'predictions_before_outcomes.npz') as pr,np.load(p/'terminal.npz') as z,np.load(p/'before.npz') as b:
            for k in K:
                t=k+'_';X=pr[t+'features'];Z=iq.features(X);at=pr[t+'elig'];pri=pr[t+'prior'];al=pr[t+'allow'];yz=delta(z[t+'base_z'][at,None],z[t+'measured_z'],b['goal'][at,None]);ii=np.arange(len(X))
                def obs(ch):return np.where(ch<0,0,yz[ii,ch.clip(0)])
                for ar in AR:
                    ch=pr[t+ar+'_candidate'];cov=pr[t+ar+'_cover'];est=pr[t+ar+'_estimate'];good=al&(yz>0);op=good.any(1);covered=(good&(cov>0)).any(1);positive=(good&(est>0)).any(1);fixed=obs(ch)>0
                    assert not ((fixed&~positive)|(positive&~covered)|(covered&~op)).any()
                    funnel=tables[t+ar+'_funnel'];funnel.update(eligible=len(ch),possible=int(op.sum()),covered=int(covered.sum()),ranked_positive=int(positive.sum()),chosen=int(fixed.sum()),no_scope=int((op&~covered).sum()),nonpositive=int((covered&~positive).sum()),not_selected=int((positive&~fixed).sum()),harm=int((obs(ch)<0).sum()))
                    last=np.full(len(X),-1,int);name=t+ar
                    for stamp,ss in snaps.items():
                        ch,_,_=iq.act(ss[name],Z,al,pri,cfg['prior_mass']);y=obs(ch);cc=tables[name+'_'+stamp];cc.update(stats(y));cc.update(requests=int((ch>=0).sum()),dif_prev=int((ch!=last).sum()),better_prev=int((y>obs(last)).sum()),worse_prev=int((y<obs(last)).sum()))
                        if stamp=='final':eq(ch,pr[name+'_candidate'])
                        last=ch
    for k in K:
        for ar in AR:
            name=k+'_'+ar
            for fid,c in rr['cards'][name].items():
                lp=c['trial_log_joint'];lv=c['trial_log_y'];lh=c['held_log_joint'];lhv=c['held_log_y'];gap=c['held_difference'];ct=np.array(c['held_counts']);L=ct.sum()
                if gap is not None:
                    den=ct.sum(1);mu=(ct@iq.CATS)/den;tc=tables[name+'_relative_absolute'];tc.update(cards=1,positive_relative=int(gap>0),positive_absolute_inside=int(mu[1]>0),relative_not_absolute=int(gap>0 and mu[1]<=0),relative_and_absolute=int(gap>0 and mu[1]>0))
                for key,yes in [('all',True),('both_evidence',lp>0 and lv>0),('intermediate_only',lp>0 and lv<=0),('outcome_only',lp<=0 and lv>0),('neither',lp<=0 and lv<=0)]:
                    if not yes:continue
                    tc=tables[name+'_evidence_'+key];tc.update(cards=1,held_both_sign=int(lh>0 and lhv>0),held_joint_pos=int(lh>0),held_y_pos=int(lhv>0),train_joint=float(lp),train_y=float(lv),held_joint=float(lh),held_y=float(lhv),repeated_exposures=int(L))
                if ar!='group' or gap is None:continue
                ep,act=map(int,fid.split(':'));tables2=sample[k,ep,act];mask=tables2.sum(2);ctgap=[]
                if (mask[[0,2]]<2).any():continue
                for v in [0,2]:
                    net=tables2[v]@iq.CATS;ctgap.append(float(net[1]/mask[v,1]-net[0]/mask[v,0]))
                u,g=ctgap;tc=tables[name+'_sampling'];tc.update(cards=1,uniform_gap=u,matched_gap=g,held_gap=gap,uniform_abs=abs(u-gap),matched_abs=abs(g-gap),uniform_pos=int(u>0),matched_pos=int(g>0),held_pos=int(gap>0),uniform_sign=int(np.sign(u)==np.sign(gap)),matched_sign=int(np.sign(g)==np.sign(gap)))
    return dict(source=i,tables=tables)
def main():
    r=E/'run2';all=defaultdict(Counter);dest=r/'channel_diagnostics';dest.mkdir()
    with ProcessPoolExecutor(max_workers=4) as ex:
        for row in ex.map(work,js(r/'start.json')['cfg']['sources']):
            save(dest/(str(row['source'])+'.json'),row)
            for k,v in row['tables'].items():all[k].update(v)
    save(dest/'summary.json',all);print('Saved independent time and channel diagnostics.',flush=True)
if __name__=='__main__':main()
