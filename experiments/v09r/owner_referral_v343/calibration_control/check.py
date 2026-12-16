"""Descriptive reuse only. Fit on paid verification, never use held labels to fit a score."""
from pathlib import Path
import sys,json,math
from collections import Counter,defaultdict
import numpy as np
import torch
E=Path(__file__).resolve().parents[1];ROOT=E.parents[2];sys.path.insert(0,str(E));sys.path.insert(0,str(ROOT/'src'))
from measure import read,save,evs,lab,stats,scoreforecast
from rfl_owner_referral_v343 import Model,Verify,encode
def study(i):
    R=E/'run1';seed=read(E/'contract.json')['seed']+i;net=Model(seed)
    with np.load(R/f'{i}_D_final.npz') as w:net.net.load_state_dict({k:torch.from_numpy(w[k].copy()) for k in w})
    rows={};base={};ys={};held={};outs=defaultdict(dict)
    for e in evs(R/f'{i}.jsonl.gz'):
        if e.get('phase')=='verify':
            r=e.get('r')
            if e['ev']=='trial_plan':rows[r]=e
            if e['ev']=='path':
                if e['tok']=='B':base[r]=e['z']
                elif int(e['tok'])==rows[r]['moves']['D'][0]:ys[r]=e['z']
        if e['ev']=='held_plan':held[e['r']]=e
        if e['ev']=='path' and e['phase']=='test':outs[e['r']][e['rc']['b']]=(e['z'],e['rc']['executed'])
    assert rows.keys()==base.keys()==ys.keys() and len(rows)==1152
    avg=Verify(seed);full=Verify(seed)
    for start in range(0,len(rows),192):
        rs=list(rows)[start:start+192];publ=[rows[r]['pub'] for r in rs];X=encode(publ);k=[p[1] for p in publ];b,g,p,u=net.ask(X,k)
        assert all(rows[r]['moves']['D']==[int(b[j]),int(g[j])] for j,r in enumerate(rs))
        target=[lab(base[r],ys[r],int(g[j])) for j,r in enumerate(rs)]
        for cal in (full,avg):
            cal.add(X,b,g,p,target)
            if cal is avg:cal.data[-1][0][:,:-1]=0.
            cal.fit(72)
    with np.load(R/f'{i}_D_verify.npz') as w:assert np.allclose(full.w.detach().numpy(),w['w'],atol=1e-6)
    assert np.all(avg.w.detach().numpy()[:-1]==0)
    publ=[q['pub'] for q in held.values()];X=encode(publ);bs,gs,p,u=net.ask(X,[q[1] for q in publ]);qa=avg.predict(X,bs,gs,p);qf=full.predict(X,bs,gs,p)
    arr=list(held.values());n=len(arr);equal=np.zeros(n,bool)
    for j in range(0,n,48):
        idx=np.arange(j,j+48);n0=sum(q['msgs']['D_candidate'] is not None for q in arr[j:j+48])
        applicable=qa[idx,0]-qa[idx,1];equal[idx[np.argsort(-applicable,kind='stable')[:n0]]]=True
    S=defaultdict(Counter)
    for j,e in enumerate(arr):
        r=e['r'];z,a0=outs[r][None];b=int(bs[j]);g=int(gs[j]);y,a=outs[r][b];t=lab(z,y,g)
        assert e['forecast']['D']['b']==b and np.allclose(e['forecast']['D']['q'],qf[j],atol=2e-6)
        for name,pr in [('raw',p[j]),('global',qa[j]),('context',qf[j])]:
            scoreforecast(S['cal/'+name],pr,t);act=pr[0]>pr[1];S[name].update(n=1,messages=int(act),**stats(z,y if act else z,g,a0,a if act else a0))
        for name,act in [('global_matched',equal[j])]:
            S[name].update(n=1,messages=int(act),**stats(z,y if act else z,g,a0,a if act else a0))
        cg=qf[j,0]>qf[j,1]
        if cg!=equal[j]:S['equal_disagree'].update(n=1,only_context=int(cg),only_global=int(equal[j]),context_rescue=int(cg and t==0),context_harm=int(cg and t==1),global_rescue=int(equal[j] and t==0),global_harm=int(equal[j] and t==1))
    assert S['context']['messages']==S['global_matched']['messages']
    return dict(i=i,stats=S,intercept=avg.w.detach().numpy()[-1].tolist())
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    assert read(E/'run1/exit.json')['complete'];p=defaultdict(Counter);ss=[study(i) for i in range(8)]
    for s in ss:
        for k,x in s['stats'].items():p[k].update(x)
    save(Path(__file__).parent/'results.json',dict(sources=ss,pooled=p,added_episodes=0))
    print('verified bias-only comparison / no added environment paths')
if __name__=='__main__':main()

