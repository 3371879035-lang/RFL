"""Proper scores on identical factual questions at warm, half and full practice. Held measurement only."""
import json
from collections import Counter,defaultdict
import numpy as np
from review340 import E,R,events,read,theta
def source(i):
    stages=['p0','p12','p24'];weights={}
    for k in stages:
        with np.load(R/f'{i}_{k}.npz') as fs:weights[k]=dict(fs.items())
    roots=[];sums=defaultdict(Counter)
    for e in events(R/f'{i}.jsonl.gz'):
        if e['event']=='origin':mu,sd=map(np.array,e['scale'])
        if e['event']!='field_answer' or not e['sites']:continue
        z=e['z'];rr=e['sites'];a=np.array([s['a'] for s in rr]);x=np.array([s['x'] for s in rr]);alive=x[:,8].astype(int)+2*x[:,9].astype(int)
        xx=np.c_[np.tanh((x-mu)/sd),np.eye(4)[a]].astype('f');ys=np.array(e['ys']);q=np.arange(len(rr));bad=(np.arange(4)[None,:]&~alive[:,None])!=0
        roots.append(e['root'])
        for k,w in weights.items():
            h=xx
            for j in (0,2):h=np.tanh(h@w[f'{j}.weight'].T+w[f'{j}.bias'])
            u=h@w['4.weight'].T+w['4.bias'];base=theta(np.where(bad,-1e9,u[:,:4]));cond=theta(np.where(bad[:,None,None,:],-1e9,u[:,4:68].reshape(-1,4,4,4)))
            joint=base[:,None,:,None]*cond;c=Counter()
            for l in range(len(a)):
                for b in range(4):
                    if a[l]==b:continue
                    y=ys[l,b];c['actions']+=1;c['joint_nll']-=np.log(max(1e-30,float(joint[l,b,z,y])))
                    for g in (1,2):
                        if not g&alive[l]:continue
                        p=joint[l,b];M=np.arange(4)[:,None];Y=np.arange(4)[None,:];lost=(M&~Y)!=0
                        pr=[float(base[l,(np.arange(4)&g)==0].sum()),float(p[(~lost)&(((Y&~M)&g)!=0)].sum()),float(p[lost].sum())];true=[not z&g,bool((y&~z)&g) and not z&~y,bool(z&~y)]
                        c['queries']+=1
                        for tag,pp,v in zip(('risk','rescue','harm'),pr,true):
                            c[tag+'_brier']+=(pp-v)**2;c[tag+'_pred']+=pp;c[tag+'_actual']+=int(v)
            dest=sums[k];dest['roots']+=1;dest['queries']+=c['queries'];dest['actions']+=c['actions']
            for tag,u in c.items():
                if tag in ('queries','actions'):continue
                dest[tag+'_rootmean_sum']+=u/c['actions' if tag=='joint_nll' else 'queries']
    return dict(source=i,stages=sums)
def main():
    assert read(E/'results.json')['native']['complete'];ss=[source(i) for i in range(8)];all0=defaultdict(Counter)
    for s in ss:
        for k,c in s['stages'].items():all0[k].update(c)
    aa={k:{kk.replace('_rootmean_sum',''):v/c['roots'] if kk.endswith('_rootmean_sum') else v for kk,v in c.items()} for k,c in all0.items()}
    with (E/'same_questions.json').open('x',encoding='utf8') as f:json.dump(dict(weight='equal roots with at least one feasible legal site; equal eligible named-goal-and-action queries within each root; not independent samples',summary=aa,sources=ss),f,indent=2)
    print(aa)
if __name__=='__main__':main()
