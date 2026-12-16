"""Re-read fresh paths and independently reconstruct scores from the three frozen checkpoints."""
from pathlib import Path
import sys,csv,json,hashlib
from collections import defaultdict,Counter
import torch,numpy as np
E=Path(__file__).resolve().parent;R=E/'run1';P=E.parent;B=P/'run1'
sys.path.insert(0,str(P))
from review337 import read,events,mask,first,rel,stat,change,input_at,prefix,net_eval,proper,hashstate,choose
from contrast_diagnostic import accum
C=read(E/'contract.json');HEADS=('end','path','relative');F=('veto','closed','alt')
def dump(name,x):
    with (E/name).open('x',encoding='utf8') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def main():
    torch.set_num_threads(1);ex=read(R/'exit.json');start=read(R/'start.json');assert ex['complete'] and start['contract']==C
    for p,h in start['pins'].items():assert hashlib.sha256((P.parents[2]/p).read_bytes()).hexdigest()==h
    table=defaultdict(Counter);outcomes=defaultdict(Counter);changed=defaultdict(Counter);diag=defaultdict(Counter);cs=defaultdict(Counter);inst=Counter();life=[];gates=Counter();count=Counter();cases={};coverage=Counter()
    for i in C['sources']:
        raw={};sites={};counts=Counter();final=read(R/f'{i}.json');former=read(B/f'{i}.json')
        for seq,e in enumerate(events(R/f'{i}.jsonl.gz')):
            assert seq==e['seq'];ev=e['event'];k=(e.get('phase'),e.get('tag'),e.get('arm'),e.get('root'))
            if ev=='origin':
                org=e;assert e['seed']==C['seed']+i and e['anchor']==former['kept']['path'] and e['sha']==final['relative']
                assert e['fit']['seen']==96 and sum(b['steps'] for b in e['fit']['blocks'])==144
            elif ev=='path':
                assert k not in raw and mask(e['trace'])==e['Z'] and 1<=len(e['trace'])<=14
                assert all(ix==row['at']['t'] for ix,row in enumerate(e['trace']))
                raw[k]=e;counts.update(episodes=1,steps=len(e['trace']))
            elif ev=='choice':
                assert k in raw and k not in sites;s=e['site'];sites[k]=s
                if s:
                    assert s['x']==input_at(raw[k]['trace'],s['t']) and raw[k]['trace'][s['t']]['at']['action']==s['actions'][s['d']]
            elif ev=='retain':decision=e['verdict']
            elif ev=='end':assert counts==e['counts']==final['counts']
        count.update(counts)
        def get(r,m,ph='held',tag='policy'):return raw[ph,tag,m,r]
        banks=org['banks'];oldbanks=next(events(B/f'{i}.jsonl.gz'))['banks']
        fresh=sum(banks.values(),[]);assert len(set(fresh))==len(fresh) and not set(fresh)&set(sum(oldbanks.values(),[]))
        z=[get(r,'anchor','panel')['Z'] for r in banks['panel']];y=[get(r,'relative','panel')['Z'] for r in banks['panel']]
        kept='draft' if y!=z and all(not a&~b for a,b in zip(z,y)) else 'current'
        assert decision['role']==kept==final['kept'] and decision['profiles']==dict(current=z,draft=y);gates[kept]+=1
        rows=[];forecast=defaultdict(list);li=defaultdict(Counter);eligible=0
        for r in banks['held']:
            pa={m:get(r,m) for m in C['arms']};Z={m:p['Z'] for m,p in pa.items()}
            for m,v in Z.items():stat(table[m],v);stat(li[m],v)
            new=get(r,'relative','held','installed');assert new['trace']==pa['relative' if kept=='draft' else 'anchor']['trace']
            stat(inst,new['Z']);change(outcomes['anchor_to_installed'],Z['anchor'],new['Z'])
            for m in ('base','anchor','path','end','veto'):change(outcomes[m+'_to_relative'],Z[m],Z['relative'])
            s={m:sites['held','policy',m,r] for m in (*F,*HEADS)}
            if not s['veto']:
                assert all(j is None for j in s.values()) and all(pa[m]['trace']==pa['veto']['trace'] for m in s)
                continue
            eligible+=1;sk=s['veto'];t=sk['t'];a=sk['actions'];K=pa['veto']
            for j,m in enumerate(F):
                assert s[m]['d']==j
                if j:prefix(K,pa[m],t,a[j])
            zz=[Z[m] for m in F];d,w=zip(*(first(pa[m]['trace'],t) for m in F))
            rows.append(dict(r=r,x=sk['x'],actions=a,times=d,ys=zz))
            coverage.update(eligible=1,strictly_ordered_root=int(any(rel(v,u) for v in zz for u in zz)),different_ends=int(len(set(zz))>1),both_choice_matters=int(3 in zz and min(zz)!=3))
            for m in HEADS:
                assert s[m]['actions']==a and s[m]['t']==t and s[m]['x']==sk['x'];j=s[m]['d']
                assert pa[m]['trace']==pa[F[j]]['trace'];forecast[m].append(s[m]);cs[m][F[j]]+=1
            for m in ('end','path'):
                if s[m]['d']!=s['relative']['d']:
                    change(changed[m+'_to_relative'],Z[m],Z['relative'])
            g=rel(Z['relative'],Z['path'])
            if g:cases.setdefault('gain' if g==1 else 'loss',dict(i=i,r=r,t=t,actions=a,masks=zz,times=d,picks={m:s[m]['d'] for m in HEADS}))
        for m in HEADS:
            ck=(R/f'{i}_relative.pt') if m=='relative' else (B/f'{i}_{m}.pt');st=torch.load(ck,weights_only=True,map_location='cpu')
            assert hashstate(st)==(final['relative'] if m=='relative' else former['hash'][m])
            sc,pi,p=net_eval(st,rows);assert np.max(np.abs(sc-np.array([q['scores'] for q in forecast[m]])))<2.e-5
            assert [choose(a) for a in sc]==[q['d'] for q in forecast[m]]
            d=proper(rows,pi,p);cs[m].update(d)
            for n,q in enumerate(rows):
                zz=q['ys'];prob=np.einsum('z,azgt->agt',pi[n],p[n])
                for g in range(2):
                    tt=np.array([q['times'][j][g] for j in range(3)])
                    if tt[0]==-2:continue
                    accum(diag[m],'terminal',(tt==-1).astype(float)[:,None],prob[:,g,14,None])
                    accum(diag[m],'time',np.eye(15)[np.where(tt==-1,14,tt)],prob[:,g])
                for j,(a,b) in enumerate(((1,0),(2,0),(2,1))):
                    label=rel(zz[a],zz[b])
                    if label:diag[m].update(strict_pairs=1,correct=int(np.sign(sc[n,j])==label))
        life.append(dict(source=i,world=org['world'],gate=kept,eligible=eligible,**{m:v['both'] for m,v in li.items()}))
    assert count==ex['counts'] and all(z['n']==C['budget']['held_roots'] for z in table.values())
    for m in HEADS:
        q=cs[m]
        for lb in ('end','path'):q[lb+'_joint_nll']=q[lb+'_joint_nll_sum']/q['roots']
        q['conditional_time_nll']=q['conditional_time_nll_sum']/q['newly_lost'];q['lag_mae']=q['abs_expected_lag_error_sum']/q['newly_lost']
        for nm in ('terminal','time'):
            for f in ('shared','within','total'):diag[m][nm+'_'+f+'/field']=diag[m][nm+'_'+f]/diag[m][nm+'_field_n']
    evidence=dict(physical=count,paid_new_extra_trials=0,coverage=coverage,raw=table,installed=inst,source_kept=gates,paired=outcomes,changed_choices=changed,scores=cs,decomposition=diag,life=life,examples=cases)
    dump('results.json',evidence)
    with (E/'comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['policy','tasks','both','timely','intact'])
        for m,v in list(table.items())+[('relative_installed',inst)]:wr.writerow([m,*(v[j] for j in ('n','both','timely','intact'))])
    print(dict(count),'raw both',{k:v['both'] for k,v in table.items()},'kept',dict(gates),'installed both',inst['both'])
if __name__=='__main__':main()
