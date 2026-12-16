"""Reconstruct same-prefix trials, options, retained policies and calibration from stored trajectories.
This program does not run an environment, update weights, or choose a replacement policy.
"""
from pathlib import Path
import csv,hashlib,json,sys,math
from collections import Counter,defaultdict
from random import Random
import numpy as np
E=Path(__file__).resolve().parent;R=E/'run1';P=E.parent/'live_reaction_v340';sys.path.insert(0,str(P))
from review340 import read,events,Weights,match_scores,mask,input_at
C=read(E/'contract.json');ROUTES='NLK'
def save(p,obj):
    with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def bump(v,key,**vals):v[key].update(vals)
def rel(z,y):return int(z!=y and z&y==z)-int(z!=y and z&y==y)
def category(z,y,g):
    if z&~y:return 3
    if g&y&~z:return 2
    return int(not g&z)
def cmp(c,z,y):
    c['n']+=1;c['gain']+=int(rel(z,y)>0);c['loss']+=int(rel(z,y)<0)
    c['trade']+=int(bool(z&~y) and bool(y&~z));c['same']+=int(y==z)
    c['both_added']+=int(y==3 and z!=3);c['both_lost']+=int(z==3 and y!=3)
class NewWeights:
    def __init__(self,i):self.i=i;self.w={}
    def get(self,n,s,mu,sd):
        if n not in self.w:
            with np.load(R/f'{self.i}_{n}.npz') as q:self.w[n]=dict(q.items())
        w=self.w[n];p=s['p'];g=p['g'];vec=np.array([*np.tanh((np.array(s['x'])-mu)/sd),*np.eye(4)[s['a']],*np.eye(4)[p['b']],int(g==1),int(g==2),p['risk'],p['rescue'],p['harm'],p['wait'],p['adv']],dtype='f')
        for k in (0,2):vec=np.tanh(w[f'{k}.weight']@vec+w[f'{k}.bias'])
        h=(w['4.weight']@vec+w['4.bias']).reshape(3,4);d=np.exp(h-h.max(axis=1,keepdims=True));q=d/d.sum(axis=1,keepdims=True)
        score=np.r_[q[:2,2]-q[:2,3],0.] if n[0]=='p' else q@np.array([0,1,1,2],dtype='f')
        return dict(p=q,scores=score,route=int(score.argmax()))
def add_forecast(c,r,h,k,z,y,g):
    truths=[not (z&g),category(z,y,g)==2,bool(z&~y)]
    c['n']+=1
    for j,p,t in zip(('risk','rescue','harm'),(k,r,h),truths):
        c[j+'_pred_sum']+=float(p);c[j+'_events']+=int(t);c[j+'_sqerr']+=(p-t)**2
def f_old(c,p,z,y,g):add_forecast(c,p['rescue'],p['harm'],p['risk'],z,y,g)
def f_new(c,p,d,z,y,g):
    pp=p['p'];add_forecast(c,pp[d][2],pp[d][3],sum(pp[2][k] for k in range(4) if not k&g),z,y,g)
def analysis(i):
    stat=defaultdict(Counter);cost=Counter();bills=defaultdict(Counter);seq=-1;tw=NewWeights(i)
    held=defaultdict(dict);tickets=[];batch=[];pending={};lits={};train={};examples={};ballot={};inc={'paired':'N','ordinary':'N'};frozen=None;sealed=False
    weights=set();fit=[];wins=[];tset={s:set() for s in ('practice','ordinary','whole','held')};ordinary_ids=set()
    origin=None;keywh=None;current_r=None;triple=False;trainroots=positive=ordpos=0;wpaths=Counter()
    def flush():
        if not train:return
        assert (not train['live']['first'] and len(train)==1 and not triple) or (len(train)==3 and triple)
    def actcheck(v0,base):
        if not v0['actual']:
            assert v0['digest']==base['digest'];return
        q=v0['actual'];tt=q['t'];assert v0['before']==base['prefix'][tt] and v0['at_x']==base['raw'][tt]['at']['x'] and q['b']!=base['raw'][tt]['at']['action']
    for e in events(R/f'{i}.jsonl.gz'):
        seq+=1;assert e['seq']==seq;k=e['event'];ph=e.get('ph');r=e.get('r');role=e.get('role');key=(ph,r,role)
        if k=='weights':
            assert frozen is None
            with np.load(R/f"{i}_{e['key']}.npz") as st:
                hh=hashlib.sha256()
                for nm in sorted(st):hh.update(nm.encode());hh.update(st[nm].tobytes())
                assert hh.hexdigest()==e['sha']
            weights.add(e['key'])
        elif k=='origin':
            origin=e;prior=e['proposer'];assert prior==read(P/'run1'/f'{i}.json')['models']['served']
            ow=Weights(i,*e['scale']);mu,sd=map(np.asarray,e['scale']);yr=Random(e['seed']*139+13);er=Random(e['seed']*131+7)
            assert e['parameters']['paired']==e['parameters']['ordinary']
        elif k=='intent':assert key not in pending;pending[key]=e
        elif k=='literal':
            assert key in pending and key not in lits;lits[key]=e['choice']
        elif k=='path':
            tr=e['trace'];z=e['z'];q=e['actual'];sites=e['sites'];route=e['route'];first=sites[0] if sites else None
            assert z==mask(tr) and 0<len(tr)<=14 and all(a['at']['t']==j for j,a in enumerate(tr))
            cost.update(episodes=1,steps=len(tr));bump(stat,'cost/'+ph,episodes=1,steps=len(tr))
            for m in e['charge']:bills[m].update(episodes=1,steps=len(tr))
            if ph!='answer':tset[ph].add(r)
            ref=pending.pop(key,None);assert (ref is None)==(not sites) and (route is None)==(not sites)
            assert lits.pop(key,None)==q and (q is None)==(not sites or route>=len(sites))
            pred=None
            if first:
                pred=ref['forecast'];assert (ref['site'],ref['route'])==(first,route)
                assert route==(e['force'] if e['force'] is not None else (pred['route'] if pred else 0))
                assert (pred is None)==(e['model']=='N')
                if pred and (ph in ('held','answer') or (ph in ('ordinary','practice') and r%23==0)):
                    p=tw.get(e['model'],first,mu,sd);assert p['route']==pred['route'] and np.allclose(p['p'],pred['p'],atol=2e-6) and np.allclose(p['scores'],pred['scores'],atol=2e-6)
                    stat['verified']['decision_weights']+=1
                if q:
                    ss=sites[route];assert q==dict(t=ss['t'],b=ss['p']['b'],slot=route) and tr[q['t']]['at']['action']==q['b']
                for s in sites:assert s['x']==input_at(tr,s['t']) and s['p']['adv']>0
            if ph in ('held','answer'):
                alarms=[]
                for t,a in e['elig']:
                    x=input_at(tr,t);b=ow.get(prior,dict(x=x,a=a));stat['verified']['old_scores']+=1
                    if b['adv']>0:
                        s=sites[len(alarms)];assert s['t']==t and s['x']==x and s['a']==a;match_scores(b,s['p']);alarms.append(t)
                    assert tr[t]['at']['action']==(q['b'] if q and q['t']==t else a)
                assert alarms==[s['t'] for s in sites]
            row=dict(z=z,actual=q,route=route,first=first,sites=sites,forecast=pred,model=e['model'],digest=digest(tr))
            if q:row.update(before=digest(tr[:q['t']]),at_x=tr[q['t']]['at']['x'])
            if ph=='practice':
                if r!=current_r:
                    flush();train={};triple=False;assert role=='live';current_r=r;trainroots+=1
                assert role not in train
                if e['route']==2:row.update(raw=tr,prefix={a['t']:digest(tr[:a['t']]) for a in sites})
                train[role]=row
            elif ph=='ordinary':
                assert r not in ordinary_ids;ordinary_ids.add(r);ordpos+=bool(first)
                force=er.randrange(3) if er.random()<.5 else None;assert e['force']==force
            elif ph=='whole':
                if role=='prior':keywh=r;bb={};wpaths[r]+=1
                assert keywh==r;bb[role]=z
                if role!='prior':
                    arm,what=role.split('_');assert e['model']==(inc[arm] if what=='inc' else arm[0]+str(len(fit)))
                    if what=='draft':
                        b=ballot.setdefault(arm,Counter(inc=0,prior=0,draft=0));b['prior']+=rel(bb[arm+'_inc'],bb['prior']);b['draft']+=rel(bb[arm+'_inc'],z)
            elif ph in ('held','answer'):
                assert frozen is not None and ((ph=='answer')==sealed)
                if role=='K':row.update(raw=tr,prefix={a['t']:digest(tr[:a['t']]) for a in sites})
                if role in frozen:assert e['model']==frozen[role]
                assert role not in held[r];held[r][role]=row
        elif k=='triple':
            assert not triple and r==current_r and train['live']['route']==e['route'];rr={a['route']:a for a in train.values()};assert set(rr)=={0,1,2}
            z=rr[2]['z'];g=e['g'];zs=[a['z'] for a in (rr[0],rr[1],rr[2])];assert zs==e['zs'];assert [category(z,y,g) for y in zs[:2]]+[z]==e['labels']
            for d in rr:
                assert rr[d]['first']==rr[2]['first'] and rr[d]['first']['p']['g']==g
                actcheck(rr[d],rr[2])
            triple=True;positive+=1;labs=e['labels']
            bump(stat,'train/answers',alarms=1,risk=int(not z&g),now_rescue=int(labs[0]==2),now_harm=int(labs[0]==3),later_rescue=int(labs[1]==2),later_harm=int(labs[1]==3))
            quarter=(trainroots-1)//576+1;live=train['live'];route=live['route'];prefix='training_quarter/'+str(quarter)+'/'
            f_old(stat[prefix+'original_N'],live['first']['p'],z,zs[0],g)
            f_new(stat[prefix+'before_trial_N'],live['forecast'],0,z,zs[0],g)
            bc=stat[prefix+'choices'];bc[ROUTES[route]]+=1
            bc['named_rescue']+=int(category(z,zs[route],g)==2);bc['harm']+=int(bool(z&~zs[route]))
        elif k=='fit':
            assert e['h']==len(fit)+1 and e['bill']==dict(bills)
            assert e['fit']['paired']['all']==positive and e['fit']['ordinary']['all']==ordpos
            for m in bills:assert e['fit'][m]['n']==C['updates_per_tranche']
            assert e['bill']['paired']['episodes']==e['bill']['ordinary']['episodes'];fit.append(e)
        elif k=='inherit':
            m=e['arm'];assert e['ballot']==dict(ballot[m]) and e['inc']==inc[m] and e['draft']==m[0]+str(e['cycle']*4)
            win=max(('inc','prior','draft'),key=ballot[m].get);assert e['winner']==win
            inc[m]=dict(inc=inc[m],prior='N',draft=e['draft'])[win];assert e['served']==inc[m]
            wins.append(e);stat['whole/'+m][win]+=1;ballot.pop(m)
        elif k=='freeze':
            flush();train={};frozen=e['models'];assert not pending and not lits and len(fit)==32 and not sealed
            assert frozen['served']==inc['paired'] and frozen['ordinary']==inc['ordinary'] and all(n=='N' or n in weights for n in frozen.values());assert e['bill']==dict(bills)
        elif k=='allocation':
            assert not sealed;assert yr.sample(e['pool'],len(e['guided']))==e['random'];tickets.append(e)
        elif k=='seal_held':
            assert frozen and len(held)==C['held_per_source'] and all(len(rows)==10 and 'L' not in rows for rows in held.values());sealed=True
        elif k=='end':
            assert sealed and e['cost']==dict(cost) and e['bill']==dict(bills)
    assert seq>=0 and not pending and not lits and len(wins)==16 and len(wpaths)==384 and all(x==1 for x in wpaths.values())
    assert len(tset['practice'])==trainroots==2304 and len(ordinary_ids)==trainroots+2*positive
    assert all(tset[a].isdisjoint(tset[b]) for a in tset for b in tset if a!=b)
    assert len(tset['held'])==len(held)==384 and bills['paired']['episodes']==bills['ordinary']['episodes']
    for m,b in bills.items():stat['charge/'+m].update(b)
    for j in range(0,len(tickets),14):
        run=tickets[j:j+14];order=C['banks']['held'][0];hh=((run[0]['batch']-order)%C['stride'])*3
        rr=[order+(h%3)*C['stride']+h//3 for h in range(hh,hh+C['matched_batch'])]
        smset={};raset={};drop=set()
        for t,e in enumerate(run):
            assert e['t']==t and e['batch']==rr[0]
            avail={r0:slot for r0 in rr for slot,s in enumerate(held[r0]['K']['sites']) if s['t']==t}
            assert [list(x) for x in avail.items()]==e['avail']
            want=[r0 for r0,slot in avail.items() if r0 not in smset and r0 not in drop and held[r0]['served']['route']==slot]
            pool=[r0 for r0 in avail if r0 not in raset];n=min(len(want),len(pool))
            assert e['request']==want and e['pool']==pool and e['guided']==want[:n] and len(e['random'])==n
            drop.update(want[n:]);bump(stat,'frequency',wanted=len(want),matched=n,clipped=len(want)-n)
            for name,put in (('guided',smset),('random',raset)):
                for r0 in e[name]:put[r0]=avail[r0]
        for name,put in (('guided',smset),('random',raset)):
            for r0 in rr:
                actual=held[r0][name]['actual'];assert (actual['slot'] if actual else None)==put.get(r0)
    for r,a in held.items():
        assert set(a)==set(frozen)|{'K','L','guided','random'}
        base=a['K'];first=base['first'];z=base['z'];g=first['p']['g'] if first else 0;tri=[a['old'],a['L'],base]
        for d,v0 in enumerate(tri):actcheck(v0,base)
        zs=[v0['z'] for v0 in tri];opts=[category(z,y,g) for y in zs] if first else [0,0,0]
        for m,v0 in a.items():
            assert v0['first']==first
            route=v0['route'];y=v0['z'];assert v0['digest']==tri[route if first else 2]['digest']
            b=stat['arm/'+m];cmp(b,z,y);b.update(actions=int(v0['actual'] is not None),both=int(y==3),timely=int(bool(y&1)),intact=int(bool(y&2)),harm=int(bool(z&~y)))
            if first:
                cat=opts[route];b['order_'+ROUTES[route]]+=1;b['named_rescue']+=cat==2;b['later_with_no_next']+=int(route==1 and v0['actual'] is None)
                b['old_harm_avoided']+=opts[0]==3 and cat!=3;b['introduced_harm']+=opts[0]!=3 and cat==3
                b['old_rescue_lost']+=opts[0]==2 and cat!=2;b['new_named_rescue']+=opts[0]!=2 and cat==2
            else:b['no_alarm']+=1
        for aa,bb in [('old','served'),('ordinary','served'),('random','guided'),('half','served'),('half_draft','draft'),('old','draft'),('draft','served')]:
            cmp(stat['pair/'+aa+'->'+bb],a[aa]['z'],a[bb]['z'])
        if not first:continue
        pp=first['p'];b=stat['breakdown'];b.update(alarms=1,second=len(base['sites'])==2,n_l_different=zs[0]!=zs[1],risk=not z&g,original_keeps=bool(z&g),
              possible=2 in opts[:2],now_only=opts[0]==2 and opts[1]!=2,later_only=opts[0]!=2 and opts[1]==2,both_work=opts[0]==opts[1]==2,
              risk_but_neither=not(z&g) and 2 not in opts,now_harm=opts[0]==3,no_later_choice=len(base['sites'])==1)
        c0=opts[0];b['now_category'+str(c0)]+=1
        f_old(stat['forecast/old_allN'],pp,z,zs[0],g)
        possible='both' if opts[0]==opts[1]==2 else 'N_only' if opts[0]==2 else 'L_only' if opts[1]==2 else 'neither'
        for m in ('served','draft','ordinary','guided','random'):
            route=a[m]['route'];c=stat['triage/'+m+'/'+possible];c[ROUTES[route]]+=1
            if 2 in opts[:2] and opts[route]!=2:
                c['miss_with_no_literal' if not a[m]['actual'] else 'miss_with_literal']+=1
            c['rescue']+=int(opts[route]==2);c['harm']+=int(opts[route]==3)
        for m in ('served','draft','half_draft'):
            vr=a[m];q=vr['forecast'];d=vr['route']
            if q:
                f_new(stat['forecast/'+m+'_allN'],q,0,z,zs[0],g)
                f_new(stat['forecast/'+m+'_allL'],q,1,z,zs[1],g)
            else:f_old(stat['forecast/'+m+'_allN'],pp,z,zs[0],g)
            if d==0:
                f_old(stat['forecast/old_for_'+m+'_keptN'],pp,z,zs[0],g)
                if q:f_new(stat['forecast/'+m+'_keptN'],q,0,z,zs[0],g)
                else:f_old(stat['forecast/'+m+'_keptN'],pp,z,zs[0],g)
            if d<2:
                if q:f_new(stat['forecast/'+m+'_orderedNL'],q,d,z,zs[d],g)
                else:f_old(stat['forecast/'+m+'_orderedNL'],pp,z,zs[0],g)
        d=a['served']['route'];new=opts[d];q=a['served']['forecast']
        why='lost_rescue' if c0==2 and new!=2 else 'rescued_by_waiting' if c0!=2 and new==2 and d==1 else 'avoided_harm' if c0==3 and new!=3 else 'new_harm' if c0!=3 and new==3 else None
        if why and why not in examples:examples[why]=dict(i=i,r=r,first_tick=first['t'],first_goal=g,first_a=first['a'],old=pp,route=ROUTES[d],new=q,second=None if len(base['sites'])<2 else dict(t=base['sites'][1]['t'],b=base['sites'][1]['p']['b'],g=base['sites'][1]['p']['g']),N=zs[0],L=zs[1],K=z)
    stat['verified'].update(paths=cost['episodes'],steps=cost['steps'],events=seq+1,train_roots=trainroots,training_alarms=positive,ordinary_roots=len(ordinary_ids),ordinary_alarms=ordpos,held=len(held),weights=len(weights),optimizer_steps_per_method=sum(f['fit']['paired']['n'] for f in fit),whole_rounds=len(wins)//2)
    return dict(i=i,source=origin['world'],prior=prior,param=origin['parameters'],models=frozen,stats=stat,examples=examples)
def main():
    s=read(R/'start.json');exit=read(R/'exit.json')
    for f,h in s['pins'].items():assert hashlib.sha256((E.parents[2]/f).read_bytes()).hexdigest()==h
    assert exit['complete'] and exit['done']==C['sources'];ss=[analysis(i) for i in C['sources']];pool=defaultdict(Counter)
    for s in ss:
        for k,x in s['stats'].items():pool[k].update(x)
    assert (pool['verified']['paths'],pool['verified']['steps'])==(exit['cost']['episodes'],exit['cost']['steps'])
    save(E/'results.json',dict(native=exit,pooled=pool,sources=ss))
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        fields=['n','actions','named_rescue','harm','gain','loss','trade','same','order_N','order_L','order_K','later_with_no_next','timely','intact','both','old_harm_avoided','introduced_harm','old_rescue_lost','new_named_rescue']
        out=csv.writer(f);out.writerow(['method',*fields]);out.writerows([[k[4:],*(q[x] for x in fields)] for k,q in pool.items() if k.startswith('arm/')])
    with (E/'sources.csv').open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f);ms=('old','served','draft','ordinary','guided','random');out.writerow(['source','world','served_model','ordinary_model','training_alarms','held_alarms',*(m+'_'+k for m in ms for k in ('named_rescue','harm','both'))])
        for s in ss:
            st=s['stats'];out.writerow([s['i'],s['source'],s['models']['served'],s['models']['ordinary'],st['verified']['training_alarms'],st['breakdown']['alarms'],*(st['arm/'+m][k] for m in ms for k in ('named_rescue','harm','both'))])
    print('verified',dict(pool['verified']),flush=True)
if __name__=='__main__':main()
