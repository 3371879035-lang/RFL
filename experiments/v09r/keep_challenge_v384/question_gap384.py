"""Post-hoc: were the actually rescuing requests even assigned practice value? Never used to fit/choose a policy."""
from pathlib import Path
from collections import defaultdict,Counter
import json
import numpy as np
from learn384 import Model,CATS,expit,propose
E=Path(__file__).resolve().parent;R=E/'run1'
js=lambda p:json.loads(p.read_bytes())
def main():
    assert js(R/'exit.json')['complete'];cfg=js(R/'start.json')['cfg'];out=defaultdict(Counter);cases={}
    for i in cfg['sources']:
        d=R/str(i);f=js(d/'frozen.json')
        for k in 'UT':
            t=k+'_';m=Model.restore(f[t+'focus']);c=out[k]
            for j in range(cfg['blind_panels']):
                p=d/f'{j:03}_blind'
                with np.load(p/'predictions_before_outcomes.npz') as q,np.load(p/'terminal.npz') as z,np.load(p/'before.npz') as b:
                    s=t+'focus_';ids=q[t+'elig'];gg=b['goal'][ids,None];base=z[t+'base_z'][ids,None];raw=z[t+'measured_z'];good=((base&~raw)==0)&((~base&raw&gg)!=0)
                    dp=q[s+'pre']@CATS;dq=q[s+'post']@CATS;nom=q[t+'ob3'][ids,9];J=q[s+'j'];p0=q[s+'pre'];q0=q[s+'post'];I=good.any(1)&~(good&(np.maximum(dp,dq)>0)).any(1);ii=np.arange(len(ids));a1,_=propose(dict(j=J),q['tie'][ids]);flat=(J.max(1)<=1e-10);blind=~(good&(J>1e-10)).any(1);c.update(blocked=int(I.sum()),no_positive_J_for_any_rescuer=int((I&blind).sum()),whole_site_no_positive_J=int((I&flat).sum()),different_request_has_positive_J=int((I&blind&~flat).sum()),would_nominate_rescuer=int((I&good[ii,a1]).sum()))
                    prev=q[s+'weight'];leaf=q[s+'leaf'];orig=q[s+'mix']@CATS;orig[ii,nom]=-np.inf;mins=np.full((len(ii),4),99,int)
                    for a in range(4):
                        mm=m.f[a];l0,l1=leaf[:,a,0],leaf[:,a,1];c0=mm['counts'][0][l0];c1=mm['counts'][1][l1];n0=c0.sum(1);n1=c1.sum(1);od=mm['logodds'][l1].copy();elsebest=np.maximum(0,orig[:,np.arange(4)!=a].max(1))
                        for n in range(1,9):
                            od+=np.log((c1[:,2]+n-1)/(n1+n-1))-np.log((c0[:,2]+n-1)/(n0+n-1));w=expit(od);new=(1-w)*(n0*dp[:,a]+n)/(n0+n)+w*(n1*dq[:,a]+n)/(n1+n)
                            ok=(new>elsebest)&(mins[:,a]==99);mins[ok,a]=n
                    needed=np.where(good,mins,99).min(1)
                    for N in (1,2,3,4,5,6,7,8,99):c[str(N)]+=int((I&(needed==N)).sum())
                    for ix in np.flatnonzero(I&blind&~flat)[:1]:
                        if k not in cases:cases[k]=dict(source=i,root=int(b['root'][ids[ix]]),actual_goal=int(gg[ix,0]),keep_terminal=int(base[ix,0]),tested_terminal=raw[ix].tolist(),priority=J[ix].tolist(),one_step_nomination=int(a1[ix]),both_prior_net=[dp[ix].tolist(),dq[ix].tolist()])
    with (R/'single_trial_blindspot.json').open('x',encoding='utf8') as f:json.dump(dict(summary=out,examples=cases,scope='Exploratory using presealed priorities, 1e-10 numerical cutoff. No additional real trials. Counter of k optimistic identical positive observations is only a local frozen-leaf illustration not a forecast; exact ties use strict improvement over every rival.'),f,indent=2,ensure_ascii=False)
    print(dict(out))
if __name__=='__main__':main()
