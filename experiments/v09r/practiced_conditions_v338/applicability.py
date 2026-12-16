"""Fixed, already-proposed hypotheses, diagnosed on the actually run fresh K/O/N branches. No candidate selection or fitting."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,math
import numpy as np
import torch
from review338 import E,P,R,C,events,read,net_eval,rel,choose,dump
def sgn(n):return 'positive' if n>1.e-8 else 'negative' if n < -1.e-8 else 'zero'
def main():
    torch.set_num_threads(1)
    with np.load(P/'run1'/'scale.npz') as f:mu,sd=f['center'],f['scale']
    details=[];agg=defaultdict(Counter)
    for i in C['sources']:
        hm={};par={};noms={};ver={};paths={};s0={};source=read(R/f'{i}.json')
        for e in events(R/f'{i}.jsonl.gz'):
            k=e['event'];m=e.get('arm');ep=e.get('cycle')
            if k=='origin':org=e
            elif k=='hypotheses':
                par[m,ep]=e['parent']
                for j,q in enumerate(e['rules']):hm[q['id']]=(q,m,ep,j)
            elif k=='nominate':noms[m,ep]=e['lead']
            elif k=='inherit':ver[m,ep]=e['winner']
            elif k=='path' and e.get('phase')=='held' and e['tag']=='policy' and m in ('veto','closed','alt'):paths[e['root'],m]=e['Z']
            elif k=='choice' and e.get('phase')=='held' and e['tag']=='policy' and m=='veto' and e['site']:s0[e['root']]=e['site']
        rs=[r for r in org['banks']['held'] if r in s0];sites=[s0[r] for r in rs];aa=np.array([q['actions'] for q in sites]);z=np.array([[paths[r,m] for m in ('veto','closed','alt')] for r in rs])
        xx=np.tanh((np.array([q['x'] for q in sites])-mu)/sd);sel={}
        for base in sorted(set(p['base'] for p in par.values())):
            w=torch.load(P/'run1'/f'{i}_end.pt' if base=='old_end' else R/f'{i}_{base}.pt',weights_only=True,map_location='cpu')
            sc=np.concatenate([net_eval(w,sites[n:n+128])[0] for n in range(0,len(rs),128)]);sel[base]=aa[np.arange(len(rs)),[choose(v) for v in sc]]
        for rid,(q,m,ep,j) in hm.items():
            p=par[m,ep];ac=sel[p['base']].copy()
            for h in p['rules']:
                ru=hm[h][0];sw=(ac==ru['src'])&(aa==ru['dst']).any(1)&(xx@ru['w']>=ru['cut']);ac[sw]=ru['dst']
            can=(ac==q['src'])&(aa==q['dst']).any(1);left=xx@q['w']>=q['cut'];ix=np.flatnonzero(can);groups=defaultdict(list);test=Counter();counts=Counter()
            for n in ix:
                act=list(aa[n]);b,a=z[n,act.index(q['src'])],z[n,act.index(q['dst'])];d=rel(int(a),int(b));g='in' if left[n] else 'out'
                counts[g]+=1;test[g]+=d;groups[org['modes'][str(rs[n])],tuple(act)].append((d,int(left[n])))
            null=sum(sum(f for _,f in group)*sum(d for d,_ in group)/len(group) for group in groups.values())
            both=bool(counts['in'] and counts['out']);flip=bool(both and test['in']>0>test['out'])
            separated=bool(both and test['in']/counts['in']>test['out']/counts['out'])
            placement=test['in']-null;nom=noms[m,ep]==j;kept=nom and ver[m,ep]=='condition'
            condition=dict(i=i,arm=m,epoch=ep,hypothesis=rid,src=q['src'],dst=q['dst'],axis=q['axis'],direction=q['direction'],cut=q['cut'],eligible=len(ix),
                           in_n=counts['in'],outside_n=counts['out'],gain_minus_loss_inside=test['in'],gain_minus_loss_outside=test['out'],stratum_expected=null,placement=placement,separates=separated,sign_reversal=flip,nominated=nom,adopted_at_the_time=kept)
            if q['axis']<25:condition['raw_boundary']=float(mu[q['axis']]+sd[q['axis']]*np.arctanh(np.clip(q['cut']*q['direction'],-1+1e-14,1-1e-14)))
            details.append(condition)
            for category,ok in [('all',True),('nominated',nom),('adopted',kept)]:
                if not ok:continue
                c=agg[m+'_'+category];c.update(hypotheses=1,both_sides_observable=int(both),inside_stronger=int(separated),strict_sign_reversal=int(flip))
                c['inside_effect_'+sgn(test['in'])]+=1;c['placement_'+sgn(placement)]+=1
                c['sum_signed_effect_on_all_hypothesis_uses']+=test['in'];c['sum_frequency_matched_expectation']+=null
    dump('hypothesis_transfer.json',dict(exploratory_stored_only=True,warning='The same held root can diagnose many candidates; counts are hypotheses, not independent experiments. No result changes retention.',summary=agg,details=details))
    for k,v in agg.items():print(k,v['hypotheses'],v['strict_sign_reversal'],v['inside_stronger'],v['placement_positive'],v['placement_negative'])
if __name__=='__main__':main()
