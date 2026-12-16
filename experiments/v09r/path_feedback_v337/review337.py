"""Read-only reconstruction from captured physical paths + saved weights (no arena/learner imports)."""
import csv,gzip,json,hashlib,math,sys
from pathlib import Path
from collections import Counter,defaultdict
from random import Random
import numpy as np
import torch
E=Path(__file__).resolve().parent; R=E/'run1'; ROOT=E.parents[2]
sys.path.insert(0,str(E.parent/'reopen_default_v336'))
from review336 import events,mask,input_at,prefix,stat,change,rel
def read(p):return json.loads(p.read_bytes())
C=read(E/'contract.json'); M=('end','coarse','path')
F=('veto','closed','alt'); names=('K','O','N'); H=14
POL=(*F,*M,'v336')
def choose(scores):
    a,b,c=scores
    return max((1,0,2),key=lambda j:(-a-b,a-c,b+c)[j])
def sums():return defaultdict(Counter)
def first(tr,t):
    old=tr[t]['at']['x'][-1]; out=[];why=[]
    for j,(bit,name) in enumerate(((1,'missed'),(2,'damaged'))):
        if not old&bit:d=-2;kind='already'
        else:
            flags=[k for k in range(t,len(tr)) if tr[k][name]]
            if flags:d=flags[0]-t;kind=name
            elif j==0 and any(tr[-1]['remaining']):d=len(tr)-1-t;kind='unfinished'
            else:d=-1;kind='preserved'
        assert (d==-1)==bool(mask(tr)&bit);out.append(d);why.append(kind)
    return out,why
def hashstate(state):
    h=hashlib.sha256()
    for v in state.values():h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()
def net_eval(state,rows):
    # Independent float64 implementation with survival products; no fitter, policy, or evaluator.
    w={k:v.numpy().astype(np.float64) for k,v in state.items()}
    def linear(v,key):return v@w[key+'.weight'].T+w[key+'.bias']
    es=np.eye(4);rs=np.eye(3)
    x=np.array([q['x'] for q in rows]);a=np.array([q['actions'] for q in rows]);n=len(rows)
    s=np.concatenate((np.tanh((x-w['center'])/w['scale']),es[a[:,:2]].reshape(n,8)),1)
    h=np.tanh(linear(np.tanh(linear(s,'context.0')),'context.2'))
    logits=linear(h,'mix');p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
    v=np.concatenate((np.repeat(h[:,None,:],3,axis=1),es[a],np.broadcast_to(rs,(n,3,3))),-1)
    z=linear(np.tanh(linear(v,'action.0')),'action.2').reshape(n,3,4,2,5)
    lag=np.arange(H);L=H-x[:,0].astype(int);u=lag[None,:]/np.maximum(L-1,1)[:,None]
    chi=np.stack((np.ones_like(u),np.broadcast_to(lag==0,u.shape),u,(2*u-1)**2,np.broadcast_to(np.log1p(lag)/math.log(H),u.shape)),-1)
    logit=np.einsum('nrzgd,nld->nrzgl',z,chi)+np.log(np.expm1(math.log(2)/L))[:,None,None,None,None]
    legal=lag[None,:]<L[:,None];hazard=np.exp(-np.logaddexp(0,-logit))*legal[:,None,None,None,:]
    survival=np.cumprod(1-hazard,axis=-1);before=np.concatenate((np.ones_like(survival[...,:1]),survival[...,:-1]),-1)
    mass=np.concatenate((before*hazard,survival[...,-1:]),-1);assert np.max(np.abs(mass.sum(-1)-1))<1.e-10
    u,v=np.moveaxis(mass[...,H]*x[:,None,None,8:10],-1,0)
    gm=np.stack(((1-u)*(1-v),u*(1-v),(1-u)*v,u*v),-1)
    D=np.array([[rel(i,j) for j in range(4)] for i in range(4)])
    sc=np.stack([np.einsum('nzi,ij,nzj,nz->n',gm[:,i],D,gm[:,j],p) for i,j in ((1,0),(2,0),(2,1))],1)
    return sc,p,mass
def proper(rows,p,mass):
    out=Counter()
    for idx,q in enumerate(rows):
        mix=p[idx]; probs=mass[idx];joint=np.ones((3,len(mix)))
        for a in range(3):
            for g,d in enumerate(q['times'][a]):
                if d==-2:continue
                v=probs[a,:,g]
                if d==-1:parts=[v[:,H]]*3
                else:
                    fail=v[:,:H].sum(1);coarse=v[:,0] if d==0 else v[:,1:H].sum(1)
                    parts=[fail,coarse,v[:,d]]
                    lossprob=mix@fail;tim=(mix@v[:,:H])/lossprob
                    out['conditional_time_nll_sum']-=math.log(tim[d]);out['newly_lost']+=1
                    out['abs_expected_lag_error_sum']+=abs(tim@np.arange(H)-d)
                joint*=np.stack(parts)
        ps=joint@mix;assert np.all(ps>0) and ps[0]+1.e-12>=ps[1] and ps[1]+1.e-12>=ps[2]
        for j,k in enumerate(M):out[k+'_joint_nll_sum']-=math.log(ps[j])
    out['roots']=len(rows);return out
def perf(c,z):stat(c,z)
def inc(c,k,n=1):c[k]+=n
def runlife(i,allstats,examples,life_csv):
    qpath={};decision={};reqs={};receipts=[];vs={};stats=allstats
    arc=read(R/'archive.json');warm=read(R/'warm.json')
    shp=lambda ph,k,m,tag,r:(ph,k,m,tag,r)
    bills=defaultdict(Counter);cnt=Counter();cur=defaultdict(Counter);progress=defaultdict(Counter)
    per=defaultdict(Counter);inst=defaultdict(Counter);actual=defaultdict(Counter)
    close=read(R/f'{i}.json')
    for idx,e in enumerate(events(R/f'{i}.jsonl.gz')):
        assert e['seq']==idx
        ev,ph,k,m,tag,r=[e.get(j) for j in ('event','phase','k','arm','tag','root')]
        key=shp(ph,k,m,tag,r)
        if ev=='origin':
            org=e;assert org['i']==i and org['seed']==C['seed']+i
            assert len(set(e['warm'].values()))==1 and e['warm']['end']==warm['final']
            assert e['archive_index']==[j for j,row in enumerate(arc) if row['i']==i]
        if ev=='path':
            tr=e['trace'];z=mask(tr);assert e['Z']==z and 1<=len(tr)<=14 and key not in qpath
            assert all(j==row['at']['t'] for j,row in enumerate(tr));qpath[key]=e
            cnt.update(episodes=1,steps=len(tr));stats['stages'][ph].update(episodes=1,steps=len(tr))
            for b in e['charged']:bills[b].update(episodes=1,steps=len(tr))
            if ph=='curve':perf(cur[k,m],z)
        if ev=='choice':
            assert key in qpath and key not in decision;decision[key]=e['site'];s=e['site']
            if s:
                tr=qpath[key]['trace'];t=s['t'];act=s['actions'];assert len(set(act))==3
                assert input_at(tr,t)==s['x'] and tr[t]['at']['action']==act[s['d']]
                if e['model'] in M:assert choose(s['scores'])==s['d']
        if ev=='request':
            reqs[k]=e;order=[r0 for r0 in e['roots'] if str(r0) in e['offered']]
            assert all(t==n for t,n in e['offered'].values()) and not any(shp('practice',k,'shared','K',rr) in qpath for rr in e['roots'])
            Random(org['seed']*383+k).shuffle(order)
            assert order[:C['practice']['quota']]==e['bought'] and {str(q) for q in e['bought']}==set(e['sites'])==set(e['prospective'])
            stats['acquisition']['all'].update(roots=len(e['roots']),offered=len(order),bought=len(e['bought']))
        if ev=='receipt':
            rec=e['record'];r0=rec['r'];receipts.append(r0);req=reqs[k];s=req['sites'][str(r0)];t=s['t']
            ks=[qpath[shp('practice',k,a,b,r0)] for a,b in (('shared','K'),('closed','policy'),('alt','policy'))]
            assert req['seq']<min(q['seq'] for q in ks) and max(q['seq'] for q in ks)<e['seq'] and all(q['charged']==list(M) for q in ks)
            for j in (1,2):prefix(ks[0],ks[j],t,rec['actions'][j])
            actual_x=input_at(ks[0]['trace'],t)
            assert rec['x']==s['x']==actual_x and rec['actions']==s['actions']==[q['trace'][t]['at']['action'] for q in ks]
            zz=[q['Z'] for q in ks];d,w=zip(*(first(q['trace'],t) for q in ks));assert zz==rec['ys'] and list(d)==rec['times'] and list(w)==rec['why']
            for a in M:
                ix,score=req['prospective'][str(r0)][a];assert ix==choose(score)
                perf(progress[k,a],zz[ix]);stats['prospective'][a].update(dominance_vs_keep=rel(zz[ix],zz[0]))
            for ys in w:stats['training_first_labels']['all'].update(ys)
        if ev=='update':
            assert dict(bills)==e['bill'] and len(set(q['episodes'] for q in bills.values()))==1 and all(bills[m0]==bills['end'] for m0 in M)
            own=org['archive_index'];rg=np.random.default_rng(org['seed']*593+k)
            assert len(e['schedule'])==C['practice']['steps_after_batch'] and all(len(e['loss'][b])==len(e['schedule']) and np.isfinite(e['loss'][b]).all() for b in M)
            assert receipts[-len(reqs[k]['bought']):]==reqs[k]['bought']
            for aa,bb in e['schedule']:
                assert aa==[own[j] for j in rg.integers(len(own),size=16)]
                assert bb==[receipts[j] for j in rg.integers(len(receipts),size=16)]
            updates=e
        if ev=='checkpoint':assert k in C['checks']
        if ev=='retain':vs[m]=e['verdict']
        if ev=='end':assert e['counts']==cnt==close['counts'] and e['hash']==updates['hash']==close['hash'] and close['bill']==dict(bills)
    stats['events']['all'].update(events=idx+1,episodes=cnt['episodes'],steps=cnt['steps'])
    for m in bills: stats['bill'][m].update(bills[m])
    bank=org['banks'];assert len(set(sum(bank.values(),[])))==sum(map(len,bank.values()))
    def get(r,m,ph='held',tag='policy'):return qpath[ph,None,m,tag,r]
    for m in vs:
        incs=[get(r,'incumbent','panel')['Z'] for r in bank['panel']];news=[get(r,m,'panel')['Z'] for r in bank['panel']]
        verdict='draft' if incs!=news and all(not o&~n for o,n in zip(incs,news)) else 'current'
        assert vs[m]['profiles']==dict(current=incs,draft=news) and verdict==vs[m]['role']==close['kept'][m]
        stats['gates'][m][verdict]+=1
    freq=defaultdict(list);rows=[];chosen=defaultdict(list);consider=Counter()
    compares=[('end','path'),('end','coarse'),('coarse','path')]+[(m, b) for m in ('veto','incumbent','v336','online') for b in M]
    for r in bank['held']:
        raw={m:get(r,m) for m in C['arms']};zs={m:q['Z'] for m,q in raw.items()};site={m:decision['held',None,m,'policy',r] for m in POL}
        for m,z in zs.items():perf(per[m],z)
        for m in vs:
            sel=get(r,m,'held','installed');assert sel['trace']==raw[m if close['kept'][m]=='draft' else 'incumbent']['trace']
            perf(inst[m],sel['Z'])
        for a,b in compares:change(stats['paired'][a+'_to_'+b],zs[a],zs[b])
        change(actual['end_to_path'],zs['end'],zs['path'])
        s=site['closed']
        if s is None:
            assert all(v is None for v in site.values()) and all(raw[m]['trace']==raw['veto']['trace'] for m in POL)
            continue
        zz=[zs[a] for a in F];t=s['t'];acts=s['actions'];assert all((j['x'],j['t'],j['actions'])==(s['x'],t,acts) for j in site.values())
        for j in (1,2):prefix(raw['veto'],raw[F[j]],t,acts[j])
        assert all(site[v]['d']==j for j,v in enumerate(F))
        d,w=zip(*(first(raw[f]['trace'],t) for f in F));rd=dict(root=r,x=s['x'],actions=acts,ys=zz,times=list(d))
        rows.append(rd);rngkey=(org['modes'][str(r)],tuple(acts))
        freq[rngkey].append((zz,[site[a]['d'] for a in M]))
        consider.update(eligible=1,some_masks_differ=int(len(set(zz))>1),both_reachable=int(3 in zz),both_choice_matters=int(3 in zz and min(zz)!=3))
        for q in w:stats['held_first_labels']['all'].update(q)
        for m in (*M,'v336'):
            picked=site[m]['d'];z=zz[picked];assert raw[m]['trace']==raw[F[picked]]['trace']
            c=stats['chooser'][m];inc(c,names[picked]);inc(c,'both',int(z==3));inc(c,'eligible')
            inc(c,'any_dual_discarded',int(3 in zz and z!=3));inc(c,'strictly_dominated',int(any(rel(y,z)>0 for y in zz)))
            inc(c,'rescued_vs_K',int(zz[0]!=3 and z==3));inc(c,'spoiled_vs_K',int(zz[0]==3 and z!=3))
            if m in M:chosen[m].append(site[m])
        end,coarse,path=(site[m]['d'] for m in M)
        if end!=path:
            g=stats['changed']['end_to_path'];change(g,zz[end],zz[path]);inc(g,'sum_action_tick',t);inc(actual['disagreement'],'n')
            direction='rescued' if zz[path]==3 and zz[end]!=3 else 'spoiled' if zz[end]==3 and zz[path]!=3 else 'other'
            if direction!='other':
                loser=end if direction=='rescued' else path
                earliest=min(l for l in d[loser] if l>=0)
                stats['change_loss_timing'][direction].update({'immediate' if earliest==0 else 'delayed':1})
                examples.setdefault(direction,dict(source=i,world=org['world'],root=r,t=t,visible=s['visible'],KON_actions=acts,KON_masks=zz,first_loss_lag_KON=d,first_labels_KON=w,select={m:names[site[m]['d']] for m in M},predicted_signed_margins={m:site[m]['scores'] for m in M}))
    stats['coverage']['all'].update(consider)
    for m in M:
        st=torch.load(R/f'{i}_{m}.pt',weights_only=True,map_location='cpu');assert hashstate(st)==close['hash'][m]
        scores,p,mass=net_eval(st,rows)
        errs=np.abs(scores-np.asarray([q['scores'] for q in chosen[m]]))
        assert errs.max()<2.e-5 and [choose(d) for d in scores]==[q['d'] for q in chosen[m]]
        stats['scores'][m].update(proper(rows,p,mass))
        for rule,ix in [('ordinary',i%2==0),('thermal',i%2==1)]:
            if ix:stats['strata_forecast'][rule+'_'+m].update(proper(rows,p,mass))
        fm=stats['placement'][m];j=M.index(m)
        for pairs in freq.values():
            z,choices=zip(*pairs);z=np.array(z);role=np.array(choices)[:,j]
            fm['expected_both']+=sum(float(np.mean(z[:,a]==3))*int(np.sum(role==a)) for a in range(3))
            fm['actual_both']+=int(np.sum(z[np.arange(len(z)),role]==3));fm['strata']+=1
    for m,c in cur.items():stats['curve'][str(m[0])+'_'+m[1]].update(c)
    for (k,a),c in progress.items():stats['prequential_by_block'][str(k)+'_'+a].update(c);stats['prospective'][a].update(c)
    for m,c in per.items():stats['raw'][m].update(c);stats['world'][org['world']+'_'+m].update(c)
    for m,c in inst.items():stats['installed'][m].update(c)
    life_csv.append(dict(source=i,world=org['world'],n=len(bank['held']),eligible=consider['eligible'],
                         **{m:per[m]['both'] for m in C['arms']},actions_changed=actual['disagreement']['n'],end_to_path_gains=actual['end_to_path']['strict_gain'],end_to_path_losses=actual['end_to_path']['strict_loss'],**{'kept_'+m:close['kept'][m] for m in vs}))
def main():
    torch.set_num_threads(1)
    warm=read(R/'warm.json');ex=read(R/'exit.json');beg=read(R/'start.json');ar=read(R/'archive.json')
    assert ex['complete'] and ex['done']==C['sources'] and beg['contract']==C
    for name,h in beg['inputs'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
    assert len(ar)==warm['train_rows'] and hashstate(torch.load(R/'warm.pt',weights_only=True,map_location='cpu'))==warm['final']
    stats=defaultdict(sums);examples={};ls=[]
    for i in C['sources']:runlife(i,stats,examples,ls)
    assert ex['counts']=={k:stats['events']['all'][k] for k in ('episodes','steps')}
    assert all(v['n']==C['budget']['held_roots'] for v in stats['raw'].values())
    for m,sc in list(stats['scores'].items())+list(stats['strata_forecast'].items()):
        for f in M:sc[f+'_joint_nll']=sc[f+'_joint_nll_sum']/sc['roots']
        for j in ('conditional_time_nll','abs_expected_lag_error'):sc[j]=sc[j+'_sum']/sc['newly_lost']
    output={'version':337,'raw_checked':True,'input_pins':len(beg['inputs']),'historical_rows':dict(Counter(a['stage'] for a in ar)),'params':warm['params'],
            **{k:dict(v) for k,v in stats.items()},'life':ls,'examples':examples}
    def dump(name,o):
        with (E/name).open('x',encoding='utf8') as f:json.dump(o,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
    dump('results.json',output)
    with (E/'comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['report','arm','paired_tasks','both','timely','intact'])
        for k in ('raw','installed'):
            for m,v in stats[k].items():wr.writerow([k,m,*(v[a] for a in ('n','both','timely','intact'))])
    print('verified events, physical, steps:',dict(stats['events']['all']),'eligible',dict(stats['coverage']['all']))
    for a in M:print(a,stats['raw'][a]['both'],stats['scores'][a]['end_joint_nll'],stats['scores'][a]['conditional_time_nll'])
if __name__=='__main__':main()
