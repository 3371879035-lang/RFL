"""Post-result decomposition of frozen forecasts on actual branches; never tunes a policy or runs an episode."""
from collections import defaultdict,Counter
from itertools import combinations
import json
import numpy as np
import torch
from review337 import E,R,C,M,F,H,events,read,first,net_eval,rel,names
def accum(s,group,yt,pt):
    # Errors are three physical action vectors at one reached root and one still-live goal.
    err=pt-yt;e0=err.mean(axis=0);shared=float(e0@e0)
    within=float(np.mean(np.sum((err-e0)**2,axis=1)));tot=float(np.mean(np.sum(err**2,axis=1)))
    assert abs(tot-shared-within)<1.e-10
    s.update({group+'_field_n':1,group+'_shared':shared,group+'_within':within,group+'_total':tot})
def main():
    torch.set_num_threads(1)
    table={m:Counter() for m in M};roles={m:defaultdict(Counter) for m in M};movement=defaultdict(Counter);population=Counter()
    positions=((1,0),(2,0),(2,1));life=[]
    for i in C['sources']:
        h={};sites={};org=None
        for e in events(R/f'{i}.jsonl.gz'):
            if e['event']=='origin':org=e
            if e.get('phase')!='held' or e.get('tag')!='policy':continue
            k=(e['root'],e['arm'])
            if e['event']=='path' and e['arm'] in F:h[k]=(e['trace'],e['Z'])
            if e['event']=='choice' and e['arm'] in M and e['site']:sites[k]=e['site']
        rows=[];ix=Counter()
        for r in org['banks']['held']:
            if (r,'end') not in sites:continue
            s=sites[r,'end'];tr,z=zip(*(h[r,m] for m in F));times=[first(q,s['t'])[0] for q in tr]
            rows.append(dict(r=r,x=s['x'],actions=s['actions'],ys=z,times=times))
            useful=len(set(z))>1;clock=len(set(map(tuple,times)))>1;ix.update(eligible=1,distinct_ends=int(useful),distinct_times=int(clock),different_times_same_end=int(not useful and clock))
            a,b=sites[r,'end']['d'],sites[r,'path']['d']
            if a!=b:
                c=movement[names[a]+'->'+names[b]];d=rel(z[b],z[a]);c.update(n=1,strict_gain=int(d>0),strict_loss=int(d<0),both_gained=int(z[a]!=3==z[b]),both_lost=int(z[b]!=3==z[a]))
        population.update(ix)
        for m in M:
            rec=dict(source=i,arm=m);c=table[m]
            state=torch.load(R/f'{i}_{m}.pt',weights_only=True,map_location='cpu');sc,pi,p=net_eval(state,rows)
            for k,q in enumerate(rows):
                marginal=np.einsum('z,azgt->agt',pi[k],p[k]);z=q['ys'];d=q['times'];r=q['r']
                assert np.max(np.abs(sc[k]-sites[r,m]['scores']))<2.e-5
                for g in range(2):
                    true=np.array([d[a][g] for a in range(3)])
                    if true[0]==-2:assert (true==-2).all();continue
                    tg=(true==-1).astype(float)[:,None]
                    accum(c,'terminal',tg,marginal[:,g,H,None])
                    accum(c,'time',np.eye(H+1)[np.where(true==-1,H,true)],marginal[:,g,:])
                    c['fields_with_end_contrast']+=int(len(set(true==-1))>1)
                good=tuple(rel(z[a],z[b]) for a,b in positions)
                for j,gap in enumerate(good):
                    s=sc[k,j];c['pairs']+=1;c['margin_mse_sum']+=(s-gap)**2
                    if gap==0:continue
                    a,b=positions[j];label=names[a]+'-'+names[b];right=int(np.sign(s)==gap)
                    c['strict_pairs']+=1;c['strict_sign_correct']+=right;c['strict_margin_mse_sum']+=(s-gap)**2
                    roles[m][label].update(n=1,correct=right)
    for m in M:
        c=table[m]
        for key in ('terminal','time'):
            for n in ('total','shared','within'):c[key+'_'+n+'/field']=c[key+'_'+n]/c[key+'_field_n']
        c['strict_pair_accuracy']=c['strict_sign_correct']/c['strict_pairs']
        c['strict_margin_mse']=c['strict_margin_mse_sum']/c['strict_pairs'];c['all_margin_mse']=c['margin_mse_sum']/c['pairs']
    p={'post_hoc':True,'model_selection_or_new_training':False,'population':dict(population),'diagnostics':table,'strict_pairs_by_roles':roles,'changed_choice':movement}
    with (E/'contrast_diagnostic.json').open('x',encoding='utf8') as f:json.dump(p,f,indent=2,allow_nan=False);f.write('\n')
    for m,c in table.items():print(m,{key:round(c[key],6) for key in ('terminal_shared/field','terminal_within/field','time_shared/field','time_within/field','strict_pair_accuracy','strict_pairs','strict_sign_correct','all_margin_mse')})
    print(population,movement)
if __name__=='__main__':main()
