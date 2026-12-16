"""Exploratory after V388 measured: on exactly the same purchased examples isolate what the novelty/validation factor did to proposal rotation."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,json,copy
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from learner388 import Learner
from channels388 import yval
E=Path(__file__).resolve().parent;root=E/'run1'
def rd(p):return json.loads(p.read_bytes())
def job(i):
    s=root/str(i);cfg=rd(root/'start.json')['cfg'];n=rd(root/'train_end.json')['waves'];init=rd(s/'initial388.json');counts=defaultdict(Counter);md={};last={};keys=('x','h','c','a','g','y','id')
    with np.load(E/'archive'/f'{i}.npz') as old:
        for k in 'UT':
            hist={n0:old[k+'_'+n0] for n0 in keys};md[k]=Learner(hist,'h',cfg);last[k]=init[k+'_contrast']['cards']
    for j in range(n):
        f=s/f'{j:03}_practice'
        with np.load(f/'predictions_before_outcomes.npz') as p,np.load(f/'before.npz') as b,np.load(f/'terminal.npz') as actual:
            for k in 'UT':
                t=k+'_';r=t+'contrast_';sel=p[r+'sel'];at=p[t+'elig'][sel];m=md[k]
                m.rows.append(dict(x=p[t+'features'][sel],h=p[t+'early_bank'][sel],c=p[t+'present_bank'][sel],a=p[r+'a'],g=b['goal'][at],y=actual[r+'y'],id=b['root'][at]))
        if (j+1)%cfg['epoch']:continue
        snap=rd(s/f'epoch_{j+1:03}388.json')
        for k in 'UT':
            actual=snap[k+'_contrast'];ma=md[k];ma.evidence=actual['evidence'];ma.discover();assert ma.cards==actual['cards'];ma.evidence={};ma.discover();raw=ma.cards;cc=counts[k+'_rotation']
            for grp,next0 in actual['cards'].items():
                if grp not in last[k]:continue
                prev=last[k][grp];ch=prev['id']!=next0['id'];raw0=raw.get(grp,{}).get('id');ev=actual['evidence'].get(prev['id'],{});new0=actual['evidence'].get(next0['id'],{});pos=ev.get('pos',0);neg=ev.get('neg',0);tie=ev.get('tie',0)
                cc.update(opportunity=1,actual_changed=int(ch),raw_winner_changed=int(raw0!=prev['id']),different_winner=int(raw0!=next0['id']),changed_but_raw_would_stay=int(ch and raw0==prev['id']),changed_to_untried_pair=int(ch and sum(new0.get(v,0) for v in ('pos','neg','tie'))==0),changed_without_refutation=int(ch and neg==0),changed_after_ties_only=int(ch and neg==pos==0 and tie>0),changed_despite_more_support=int(ch and pos>neg))
            last[k]=actual['cards']
    for j in range(cfg['blind_panels']):
        f=s/f'{j:03}_blind'
        with np.load(f/'predictions_before_outcomes.npz') as p,np.load(f/'terminal.npz') as z,np.load(f/'before.npz') as b:
            for k in 'UT':
                t=k+'_';at=p[t+'elig'];gg=b['goal'][at];ac=p[t+'contrast_candidate'];old=p[t+'pooled_candidate'];v=p[t+'contrast_v'];ii=np.arange(len(at));y=yval(z[t+'base_z'][at,None],z[t+'measured_z'],gg[:,None]);yp=np.where(ac>=0,y[ii,ac.clip(0)],0);yo=np.where(old>=0,y[ii,old.clip(0)],0);dp=np.where(ac>=0,v[ii,ac.clip(0)],0)-np.where(old>=0,v[ii,old.clip(0)],0)
                for name,mask in [('all_difference',ac!=old),('added',(ac>=0)&(old<0)),('removed',(ac<0)&(old>=0)),('alternative',(ac>=0)&(old>=0)&(ac!=old))]:
                    dy=(yp-yo)[mask];c=counts[t+name];c.update(n=int(mask.sum()),pred_sum=float(dp[mask].sum()),real_sum=int(dy.sum()),better=int((dy>0).sum()),worse=int((dy<0).sum()),zero=int((dy==0).sum()))
    return dict(source=i,counts=counts)
if __name__=='__main__':
    dst=root/'diagnosis';dst.mkdir();out=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=4) as ex:
        for row in ex.map(job,range(8)):
            for k,c in row['counts'].items():out[k].update(c)
            (dst/f"{row['source']}.json").write_text(json.dumps(row,indent=2),encoding='utf8')
    (dst/'summary.json').write_text(json.dumps(out,indent=2),encoding='utf8');print('isolated conditional update and proposal scoring on actual histories')
