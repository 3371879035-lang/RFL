"""After primary held readout: separate not waiting, not trying an edit, and choosing an ineffective edit. No fit, no extra episode, no admission."""
from pathlib import Path
import json,numpy as np
from collections import Counter
E=Path(__file__).resolve().parent;root=E/'run1';js=lambda p:json.loads(p.read_bytes());cfg=js(root/'start.json')['cfg'];assert js(root/'report/summary.json')['complete'];out={}
for k in 'UT':
    t=k+'_';co=Counter()
    for i in cfg['sources']:
        for j in range(cfg['blind_panels']):
            d=root/str(i)/f'{j:03}_blind'
            with np.load(d/'before.npz') as b,np.load(d/'t2_before_execution.npz') as p,np.load(d/'t3_after_receipt.npz') as l,np.load(d/'terminal.npz') as z:
                g=b['goal'];y=z[t+'y'];raw=z[t+'z'];bz=raw[:,0,None];old=z[t+'old_z'];oldy=np.where((bz&~old)!=0,-1,(~bz&old&g[:,None])!=0)
                special=((bz[:,0]&g)==0)&(oldy.max(1)<=0)&(y[:,1:5].max(1)<=0)&(y[:,5:9].max(1)>0);a=l[t+'receipt_cmd'];tim=l[t+'timing_cmd'];ii=np.arange(len(y));r=y[ii,a];success=r>0;found=success&special;timfound=(y[ii,tim]>0)&special;assert np.all(~timfound|found)
                live=l[t+'live'];score=l[t+'receipt_scores'].copy();nom=l[t+'reached'][:,9];score[ii[live],nom[live]]=-np.inf;forced=np.where(live,score.argmax(1)+5,0);fr=y[ii,forced];keep=live&(a==0);eq=fr-r;assert np.all(eq[~keep]==0)
                co.update(third_only=int(special.sum()),timing_rescued=int(timfound.sum()),gate_did_not_use_effective_wait=int((found&~timfound).sum()),response_missed_keep=int((special&(a==0)).sum()),response_missed_changed=int((special&(a!=0)&~success).sum()),third_abstain_forced_would_rescue=int((special&keep&(fr>0)).sum()),third_abstain_forced_would_harm=int((special&keep&(fr<0)).sum()),whole_abstained=int(keep.sum()),force_at_abstention_extra_good=int(((eq>0)&keep).sum()),force_at_abstention_extra_bad=int(((eq<0)&keep).sum()),force_at_abstention_delta=int(eq.sum()),force_net=int(fr.sum()),optional_net=int(r.sum()))
    assert co['third_only']==sum(co[a] for a in ['timing_rescued','gate_did_not_use_effective_wait','response_missed_keep','response_missed_changed']);out[k]=co
with (root/'report'/'misses.json').open('x',encoding='utf8') as f:json.dump(dict(by_origin=out,kind='post-hoc descriptive decomposition. Forced comparator uses the largest frozen nonnominal score irrespective of sign on the same real paths; never trained, admitted or deployed.'),f,indent=2)
print(out)
