"""Reconstruct facts, allocations, retained choices, and prediction quality without running any policy."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from random import Random
import json,csv,gzip,hashlib,math
import numpy as np
E=Path(__file__).resolve().parent;ROOT=E.parents[2];P=E.parent/'pre_alarm_feedback_v342';R=E/'run1';C=json.loads((E/'contract.json').read_bytes());arms=('D','R','O')
def read(p):return json.loads(p.read_bytes())
def save(p,j):
    with p.open('x',encoding='utf-8') as f:json.dump(j,f,ensure_ascii=False,indent=2,allow_nan=False)
def evs(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        for line in f:yield json.loads(line)
def stats(z,y,g,a,act):
    return dict(gain=int(y!=z and z&y==z),loss=int(y!=z and z&y==y),trade=int(z&y not in (z,y)),same=int(z==y),harm=int(bool(z&~y)),rescue=int(bool(g&y&~z) and not (z&~y)),both=int(y==3),timely=int(bool(y&1)),intact=int(bool(y&2)),act_changed=int(a!=act),named_already=int(bool(z&g)))
def lab(z,y,g):return 1 if z&~y else 0 if g&y&~z else 2
def trace(y,tr,rc):
    assert tr and y==(int(not any(t[7] for t in tr) and not any(tr[-1][8]))+2*int(not any(t[6] for t in tr)))
    assert (tr[0][0],tr[0][1],tr[0][2])==(rc['x'],rc['k'],rc['executed']) and rc['submitted']==(rc['b'] if rc['b'] is not None else rc['k'])
    assert rc['b']!=rc['k'] and rc['submitted'] in range(4) and rc['executed'] in range(4)
    assert all(q[0][0]==t for t,q in enumerate(tr))
def histaudit(i):
    hist=read(P/'historical/results.json')['sources'][i];cases={int(r):a for r,a in hist['cases'].items() if not a['n']}
    old={q['r']:q for q in evs(E.parent/'tried_intent_v341'/'run1'/f'{i}.jsonl.gz') if q.get('event')=='path' and q.get('role')=='K' and q.get('ph')=='held' and q.get('r') in cases}
    obs=defaultdict(dict);counter=Counter();extra=Counter()
    for q in evs(E/'history1'/f'{i}.jsonl.gz'):
        r=q['r'];src=old[r]
        if q['ev']=='keep_check':
            ot=[[t['at']['x'],t['at']['base'],t['at']['action'],t['job'],t['made'],t['heat'],int(t['damaged']),int(t['missed']),t['remaining']] for t in src['trace']]
            assert ot==q['tr'] and src['z']==q['z'];counter['no_message_checks']+=1
        else:
            b=q['receipt']['b'];assert (q['z'],q['t'],q['g'])==(src['z'],src['sites'][0]['t'],src['sites'][0]['p']['g'])
            assert src['trace'][0]['at']['x']==q['receipt']['x'] and src['trace'][0]['at']['base']==q['receipt']['k'] and src['trace'][0]['at']['action']==q['a']
            trace(q['y'],q['tr'],q['receipt']);assert b not in obs[r];obs[r][b]=q
            ss=stats(q['z'],q['y'],q['g'],q['a'],q['receipt']['executed'])
            counter.update(trials=1,initial_changed=ss['act_changed'],literal_heard_changed=(q['receipt']['executed']==b and ss['act_changed']),rescue_trials=ss['rescue'],harm_trials=ss['harm'])
        counter.update(paths=1,steps=len(q['tr']))
    ex={}
    for r in cases:
        o=old[r];a=o['trace'][0]['at'];g=o['sites'][0]['p']['g'];z=o['z'];tt=cases[r]['t0'];vs=obs[r]
        assert set(vs)==set(range(4))-{a['base']} and not any(t<tt for t,_ in o['elig'])
        safe=any(lab(z,s['y'],g)==0 for s in vs.values());tgt=any(s['y']&g for s in vs.values())
        change=any(s['receipt']['executed']!=a['action'] for s in vs.values())
        counter.update(roots=1,changeable=change,safe=safe,trade_only=tgt and not safe,no_target=not tgt,tick1_safe=tt==1 and safe,later_safe=tt>1 and safe)
        extra.update(no_act_change=not change,safe_despite_no_act_change=not change and safe)
        for b,rec in vs.items():
            if lab(z,rec['y'],g)==0 and 'safe' not in ex:ex['safe']=dict(i=i,r=r,alarm=tt,named=g,original=z,nominal=a['base'],original_actual=a['action'],message=b,new_actual=rec['receipt']['executed'],new_mask=rec['y'])
    assert dict(counter)==read(E/'history1'/f'{i}.json')['count'];return dict(verified=counter,extra=extra,examples=ex)
def soft(x):
    e=np.exp(x-np.max(x,axis=-1,keepdims=True));return e/e.sum(axis=-1,keepdims=True)
def checkweights(i,plans):
    rr=list(plans);X=np.array([p['pub'][0][1:8] for p in plans.values()],dtype='f');k=np.array([p['pub'][1] for p in plans.values()]);n=len(k);ii=np.arange(n)
    X=np.concatenate((np.tanh(X/4),np.eye(4,dtype='f')[k]),1)
    for a in arms:
        pp=plans[rr[0]]['forecast'][a]
        with np.load(R/f'{i}_{a}_final.npz') as w:
            h=X
            for j in (0,2):h=np.tanh(h@w[f'{j}.weight'].T+w[f'{j}.bias'])
            h=h@w['4.weight'].T+w['4.bias']
            if a!='O':
                with np.load(R/f'{i}_{a}_discovered.npz') as d:assert all(np.array_equal(d[key],w[key]) for key in d)
        zz=soft(h[:,:4]);joint=zz[:,None,:,None]*soft(h[:,4:].reshape(-1,4,4,4))
        gp=np.zeros((n,4,2));harm=np.zeros((n,4))
        for z in range(4):
            for y in range(4):
                unit=joint[:,:,z,y]
                if z&~y:harm+=unit
                else:
                    for j,g in enumerate((1,2)):
                        if g&y&~z:gp[:,:,j]+=unit
        if a=='O':
            dif=joint.sum(2)-zz[:,None,:];sc=dif@np.array([0,1,1,2],dtype='f');objs=np.stack((dif[:,:,1]+dif[:,:,3],dif[:,:,2]+dif[:,:,3]),-1)
        else:objs=gp-harm[:,:,None];sc=objs.max(2)
        sc[ii,k]=-100;bs=sc.argmax(1);gs=1<<objs[ii,bs].argmax(1)
        cert=np.c_[gp[ii,bs,(gs==2).astype(int)],harm[ii,bs]];p=np.c_[cert,1-cert.sum(1)]
        pred=[plans[r]['forecast'][a] for r in rr]
        assert np.array_equal(bs,[u['b'] for u in pred]) and np.array_equal(gs,[u['g'] for u in pred])
        assert np.allclose(sc[ii,bs],[u['u'] for u in pred],atol=3e-6) and np.allclose(p,[u['p'] for u in pred],atol=3e-6)
        if a!='O':
            F=np.column_stack((X,np.eye(4)[bs],(gs==1),np.ones(n)))
            with np.load(R/f'{i}_{a}_verify.npz') as w:
                for v,col in [('w','q'),('half','qh')]:
                    q=soft(np.log(np.maximum(p,1e-7))+F@w[v]);assert np.allclose(q,[u[col] for u in pred],atol=1e-5)
    return n*len(arms)
def scoreforecast(c,p,t):
    c['n']+=1
    for k,key in enumerate(('safe','harm','neutral')):
        c[key+'_pred']+=p[k];c[key+'_obs']+=int(t==k)
        c[key+'_sq']+=(p[k]-int(k==t))**2
    c['logloss']-=math.log(max(p[t],1e-12))
def analysis(i):
    S=defaultdict(Counter);cost=Counter();bill={a:Counter() for a in arms};rawsets={k:set() for k in C['banks']};tplan={};whole={};held={};out=defaultdict(dict)
    ballot={a:Counter(rescue=0,harm=0) for a in arms};retained=None;seal=False;fits=Counter();kept_e=None;firsttr=None;ex={};seen_whole=set();op=None;credit_trip=Counter()
    names=['D','R','O','D_candidate','R_candidate','O_candidate','D_raw','R_raw','D_half','R_half','matched_random']
    for q in evs(R/f'{i}.jsonl.gz'):
        ev=q['ev'];r=q.get('r')
        if ev=='origin':origin=q
        elif ev=='trial_plan':
            ph=q['phase'];assert r not in rawsets[ph];rawsets[ph].add(r);tplan[r]=q
        elif ev=='ordinary_plan':
            assert r not in rawsets['ordinary'];rawsets['ordinary'].add(r);op=q
        elif ev=='whole_plan':
            assert retained is None and r not in rawsets['whole'];rawsets['whole'].add(r);whole[r]=q
            for a in arms:
                f=q['forecast'][a];want=f['q'][0]>f['q'][1] if a!='O' else f['u']>0
                assert q['msgs'][a]==(f['b'] if want else None)
        elif ev=='fit':fits[q['phase']]+=1
        elif ev=='retain':
            assert not retained and ballot==q['ballot'] and len(seen_whole)==len(rawsets['whole'])*3
            retained={a:ballot[a]['rescue']>ballot[a]['harm'] for a in arms};assert retained==q['kept']
        elif ev=='held_plan':
            assert retained is not None and not seal and r not in held
            rawsets['test'].add(r);held[r]=q
            for a in arms:
                f=q['forecast'][a];b=f['b'];assert b!=q['pub'][1] and f['g'] in (1,2)
                t=f['q'][0]>f['q'][1] if a!='O' else f['u']>0
                assert q['msgs'][a+'_candidate']==(b if t else None) and q['msgs'][a]==(b if t and retained[a] else None)
                if a!='O':assert q['msgs'][a+'_raw']==(b if f['u']>0 else None) and q['msgs'][a+'_half']==(b if f['qh'][0]>f['qh'][1] else None)
        elif ev=='seal':
            assert len(held)==q['n']==768 and q['kept']==retained and not seal
            matched_rng=np.random.default_rng((C['seed']+i)*37+3)
            for j in range(0,len(held),48):
                vals=list(held.values())[j:j+48];num=sum(p['msgs']['D'] is not None for p in vals);sel=set(matched_rng.choice(len(vals),num,replace=False).tolist())
                assert all(p['msgs']['matched_random']==(p['forecast']['D']['b'] if j0 in sel else None) for j0,p in enumerate(vals))
            seal=True
        elif ev=='path':
            y,tr,rc,ph,tok=q['z'],q['tr'],q['rc'],q['phase'],q['tok'];trace(y,tr,rc)
            ns=len(tr);cost.update(episodes=1,steps=ns)
            if ph=='test':
                assert seal and r in held;assert held[r]['pub']==[rc['x'],rc['k']]
                b=rc['b'];assert tok==('B' if b is None else str(b)) and b not in out[r]
                out[r][b]=(y,rc['executed'],q['old'])
            elif ph=='identity':
                assert firsttr==tr and rc['b'] is None;S['identity']['root']+=1
            elif ph=='ordinary':
                assert op['r']==r and rc['b']==(None if op['b']==-1 else op['b']) and op['pub']==[rc['x'],rc['k']]
                bill['O'].update(episodes=1,steps=ns);op=None
            elif ph=='whole':
                p=whole[r];assert p['pub']==[rc['x'],rc['k']]
                if tok=='B':
                    z=y
                    for a in arms:bill[a].update(episodes=1,steps=ns)
                else:
                    assert (r,tok) not in seen_whole;seen_whole.add((r,tok));assert rc['b']==p['msgs'][tok]
                    l=lab(z,y,p['forecast'][tok]['g']);ballot[tok].update(rescue=l==0,harm=l==1);bill[tok].update(episodes=1,steps=ns)
            else:
                p=tplan[r];assert ph==p['phase'] and [rc['x'],rc['k']]==p['pub']
                if tok=='B':
                    z=y;default=rc['executed']
                    if firsttr is None:firsttr=tr
                    for a in ('D','R'):bill[a].update(episodes=1,steps=ns)
                else:
                    assert rc['b']==int(tok)
                    for a,(b,g) in p['moves'].items():
                        if rc['b']==b:
                            credit_trip[ph,a]+=1;bill[a].update(episodes=1,steps=ns)
                            c=S[f'{ph}/{a}'];c['n']+=1;c.update(stats(z,y,g,default,rc['executed']))
        elif ev=='end':kept_e=q
        else:raise ValueError(ev)
    assert kept_e['cost']==cost and kept_e['bill']==bill and kept_e['kept']==retained and read(R/f'{i}.json')['cost']==cost
    assert [len(rawsets[k]) for k in C['banks']]==[3072,1152,384,768,8448] and sum(map(len,rawsets.values()))==len(set.union(*rawsets.values()))
    assert fits=={'discovery':16,'verify':6} and all(credit_trip[ph,a]==len(rawsets[ph]) for ph in fits for a in ('D','R')) and all(bill[a]['episodes']==9216 for a in arms)
    nforecasts=checkweights(i,held)
    for r,q in held.items():
        f=q['forecast'];msg=q['msgs'];k=q['pub'][1];o=out[r]
        assert set(o)=={None}|(set(range(4))-{k})
        z,act,alarms=o[None];gr=any(y!=z and y&z==z for y,_,_ in o.values());changed=any(a!=act for _,a,_ in o.values())
        S['scope'].update(n=1,can_gain=gr,changeable=changed,base_alarm=bool(alarms),base_both=z==3)
        S['arm/B'].update(n=1,early=0,**stats(z,z,0,act,act))
        methods={n:(msg[n],f['D' if n=='matched_random' else n[0]]['g']) for n in names}
        for a in ('D','R'):
            b=f[a]['b'];g=f[a]['g'];y,aa,_=o[b];t=lab(z,y,g);st=stats(z,y,g,act,aa)
            methods[a+'_always']=(b,g)
            old=msg[a+'_raw'] is not None;now=msg[a+'_candidate'] is not None;kind='retained' if old and now else 'withdrawn' if old else 'added' if now else 'skipped'
            S['gate/'+a+'/'+kind].update(n=1,**st)
            for key in ('p','qh','q'):
                scoreforecast(S[f'cal/{a}/all/{key}'],f[a][key],t)
                if now:scoreforecast(S[f'cal/{a}/endorsed/{key}'],f[a][key],t)
            if a=='D':
                S['scope'].update(own_proposal_rescues=int(t==0),upstream_changed_safely=bool(st['rescue'] and st['act_changed']))
                key='withdrawn_harm' if kind=='withdrawn' and t==1 else 'added_rescue' if kind=='added' and t==0 else None
                if key and key not in ex:ex[key]=dict(i=i,r=r,public=q['pub'],p=f[a]['p'],q=f[a]['q'],g=g,b=b,base=z,new=y,actual_keep=act,actual_send=aa)
        for n,(b,g) in methods.items():
            y,aa,_=o[b];S['arm/'+n].update(n=1,early=b is not None,**stats(z,y,g,act,aa))
            if b is not None:S['sent/'+n].update(n=1,**stats(z,y,g,act,aa),literal_changed=aa==b and aa!=act)
        for ref,arm in [('B','D'),('R','D'),('O','D'),('matched_random','D'),('D_raw','D_candidate'),('D_candidate','D'),('R_candidate','D_candidate')]:
            u=o[None if ref=='B' else methods[ref][0]][0];y=o[methods[arm][0]][0]
            S[f'pair/{ref}->{arm}'].update(n=1,**stats(u,y,0,0,0))
    return dict(i=i,world=origin['world'],data=S,parameters=[origin['params'],origin['verifier_params']],retained=retained,whole=ballot,bill=bill,examples=ex,checked_models_on=nforecasts,cost=cost)
def main():
    native=read(R/'exit.json');assert native['complete'];st=read(R/'start.json')
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in st['pins'].items())
    with ProcessPoolExecutor(max_workers=4) as p:
        h=list(p.map(histaudit,range(8)));ss=list(p.map(analysis,range(8)))
    ht=Counter();hx=Counter();pool=defaultdict(Counter);total=Counter();billing={a:Counter() for a in arms}
    for x in h:ht.update(x['verified']);hx.update(x['extra'])
    for x in ss:
        for k,val in x['data'].items():pool[k].update(val)
        for a,bill in x['bill'].items():billing[a].update(bill)
        total.update(x['cost'])
    assert ht==read(E/'history1/exit.json')['total'] and total==native['total']
    with (E/'comparison.csv').open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);keys=['n','early','act_changed','rescue','harm','gain','loss','trade','both','timely','intact'];w.writerow(['policy',*keys])
        for n in ['B','D','R','O','D_candidate','D_half','D_raw','D_always','R_candidate','R_half','R_raw','R_always','O_candidate','matched_random']:
            c=pool['arm/'+n];w.writerow([n]+[c[k] for k in keys])
    save(E/'results.json',dict(native=native,historical=dict(total=ht,extra=hx,sources=h),pooled=pool,billing=billing,sources=ss))
    print('checked',len(ss),'sources, trajectories',total,'held predictions',sum(s['checked_models_on'] for s in ss),'historical',dict(ht))
if __name__=='__main__':main()

