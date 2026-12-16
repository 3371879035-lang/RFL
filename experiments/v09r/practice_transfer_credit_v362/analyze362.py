"""Read sealed native interventions: paid evidence, fitted per-arm updates, and out-of-sample decisions."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import csv,gzip,hashlib,json,sys
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scipy.special import expit,logsumexp
E=Path(__file__).resolve().parent;ROOT=E.parents[2];R=E/'run1'/'evaluation'; TE=R.parent/'teaching'; PRIOR=E.parent/'challenging_consensus_v361b'/'run1'
sys.path.insert(0,str(ROOT/'src'))
from rfl_practice_transfer_credit_v362 import features as meta_features,empty_history,V
from rfl_challenging_consensus_v361 import Prior
sys.path.insert(0,str(E.parent/'decision_credit_v360'))
from analyze360 import read,np,torch,desc,near,independent_book,check_path,effect,play,alternatives
C=read(E/'contract.json');ORDER=tuple(C['order']);BUY=('U','P','L','K','T')
def soft(a):return np.exp(a-logsumexp(a,axis=1,keepdims=True))
def neural(x,net):
    def lin(x,k):return x@net[k+'.weight'].T+net[k+'.bias']
    a=lin(x,'encode.0')
    h=np.tanh(lin(a*expit(a),'encode.2'))
    return np.column_stack((np.ones(len(h)),h/np.sqrt(32))),lin(h,'head')
def weights(p):
    return {k:v.numpy().astype('d') for k,v in torch.load(p,map_location='cpu',weights_only=True).items()}

def verify(i):
    scope=weights(E.parent/'experience_scope_v359'/'run1'/f'{i}_scope.pt')
    torch.set_num_threads(1);nn=weights(PRIOR/f'{i}_prior.pt')
    net=Prior(0);net.load_state_dict(torch.load(PRIOR/f'{i}_prior.pt',map_location='cpu',weights_only=True));net.eval()
    with np.load(E.parent/'panel_horizon_transfer_v358b'/'run1'/f'{i}_acquisition.npz') as o:acq=o['D4']
    fit=read(R/f'{i}_fit.json');assert set(map(int,fit['sources']))==set(C['sources'])-{i}
    xs=[];ys=[]
    for j in range(8):
        if j==i:continue
        with np.load(TE/f'{j}_paid.npz') as f:xs.append(f['features']);local=f['local']
        with np.load(TE/f'{j}_teachA_credits.npz') as f:cr=f['n_changed_better_worse_net'];target=100.*cr[:,-1]/cr[:,0]
        ys.append(np.column_stack((local,target)))
    X,Y=np.concatenate(xs),np.concatenate(ys);assert len(X)==fit['rows'];mu=X.mean(0);sd=X.std(0);sd[sd<1e-6]=1.;bias=Y.mean(0);Q=(X-mu)/sd
    with np.load(R/f'{i}_meta.npz') as mf:coef=mf['W'];near(mf['mean'],mu);near(mf['scale'],sd);near(mf['bias'],bias)
    assert abs(Q.T@(Q@coef+bias-Y)+C['meta_ridge']*coef).max()<1e-6
    fair_perm=np.random.default_rng((C['seed']+i)*89+17)
    fair_uniform=np.random.default_rng((C['seed']+i)*97+23)
    costs=defaultdict(Counter);acquired=defaultdict(Counter);direct=defaultdict(Counter)
    policies=defaultdict(Counter);pairs=defaultdict(Counter);strategy=Counter();diag=Counter();examples={}
    b=w=0;ph='buy';bl=None;supp=None;theta=P=Ws=history=None;seen=set();selected=None;bouts=[]
    def opened(row):
        nonlocal Ws,history
        ids=row['ids'];assert row['ph']==ph and len(set(ids))==len(ids) and not seen.intersection(ids)
        n=C['challenge_wave'] if ph=='challenge' else C[ph+'_per_bout'];assert len(ids)==n
        seen.update(ids);costs[ph]['scheduled']+=n
        wanted=[r for z,r in enumerate(ids) if ph in ('try','blind') or row['slot'][z]==1 or (row['slot'][z]==0 and row['planned'][z]<0)]
        if ph=='buy':
            with np.load(R/f'{i}_{b}_responses.npz') as f:Ws={k:f[k] for k in BUY}
            assert all(v.shape==(C['waves']+1,33,3) and not v[0].any() for v in Ws.values())
            history={k:[[],[],[]] for k in BUY}
        costs[ph]['reached']+=len(wanted)
        return dict(row,index={r:z for z,r in enumerate(ids)},wanted=wanted,paths=defaultdict(dict))
    def seal(row):
        nonlocal P,theta
        assert ph==row['ph'] and b==row['bout'] and C['origins'][b]==row['anchor'] and not bl['paths']
        js,sel,a,x,q,m0=independent_book(row,bl)
        if ph=='buy':
            t=C['origins'][b]
            if t:
                with np.load(E.parent/'practice_value_of_declines_v358'/'run1'/f'{i}_{t}.npz') as d:P=d['actionL_inverse'];theta=d['actionL']
            else:P=np.eye(69)/3.;theta=np.zeros(69)
        pre=m0+x@theta;lev=np.maximum(0.,(x*(x@P)).sum(1))**.5;near(pre,row['pre'])
        d=desc(row,bl,js,q,pre,lev)
        g=np.array([bl['goal'][bl['index'][r]] for r in row['ids']],int)
        co=np.array([bl['arrival']['cohort'][j] for j in js],int);act=pre>0
        bl.update(row=row,js=js,sel=sel,x=x,d=d,pre=pre,g=g,co=co,act=act)
        if ph=='buy':
            rank=np.column_stack([x,q[:,2],q[:,0],pre,pre-m0,lev,lev*pre])@acq;near(rank,row['score'])
            groups=row['groups'];assert sorted(j for group in groups for j in group)==np.flatnonzero(~act).tolist()
            assert row['paid']==[max(group,key=rank.__getitem__) for group in groups]
            for group in groups:assert len({(g[j],co[j]) for j in group})==1 and 1<=len(group)<=4
            return
        px,dx,u,e=supp
        beta=x@np.linalg.solve(np.linalg.inv(P)+px.T@px,px.T)
        _,full=alternatives(scope,dx,d,pre,beta,u,e);near(full,row['full'])
        f=np.array(row['full']);ok=act==(f>0);sign=1-2*act.astype(int)
        xpub=np.column_stack((d,f,f-pre,sign,d*sign[:,None])).astype('f').astype('d')
        independent_h,independent_l=neural(xpub,nn)
        h,base=net.read(xpub.astype('f'));near(h,independent_h);near(base,independent_l)
        bl.update(ok=ok,sign=sign,h=h,base=base)
        perm=row['perm'];assert perm==fair_perm.permutation(len(pre)).tolist()
        strata={}
        for j in perm:
            if ok[j]:strata.setdefault((co[j],g[j],bool(act[j])),[]).append(j)
        if ph=='challenge':
            assert row['wave']==w
            st=soft(base)[:,2];on=soft(base+h@Ws['L'][w])[:,2]
            scores=row['scores'];near(st,scores['P']);near(on,scores['L'])
            if w==0:assert scores['P']==scores['L']
            for n,k in enumerate(('K','T')):
                history_arrays=tuple(np.concatenate(xx) for xx in history[k]) if w else empty_history()
                xx=meta_features(xpub,h,base,ok,Ws[k][w],history_arrays,C['online_ridge'])
                guess=(xx-mu)/sd@coef[:,n]+bias[n];near(guess,scores[k])
            groups=[lst[j:j+C['group']] for lst in strata.values() for j in range(0,len(lst),C['group'])]
            assert groups==[v['group'] for v in row['tickets']]
            for group,v in zip(groups,row['tickets']):
                assert v['U']==int(fair_uniform.choice(group))
                for k in ('P','L','K','T'):assert v[k]==max(group,key=scores[k].__getitem__)
            ui=np.array([v['U'] for v in row['tickets']],int)
            probes={k:[((base[ui]+h[ui]@Ws[k][ww])@V>0.).tolist() for ww in (w-1,w)] for k in BUY} if w else {}
            assert row['probes']==probes
            return
        assert row['retained']==(selected if ph=='blind' else None)
        probabilities={'O':soft(base),**{k:soft(base+h@Ws[k][-1]) for k in BUY}}
        if ph=='blind':
            probabilities.update({k+'3':soft(base+h@Ws[k][3]) for k in ('T','U','L')})
            arr=np.array([soft(base+h@W) for W in Ws['T']])
            bl['T_path']=arr[:,:,2]-arr[:,:,0]
        assert row['send']['Z']==act.tolist()
        for k,v in probabilities.items():
            scores=row['expected_flip'][k];near(v[:,2]-v[:,0],scores)
            assert row['send'][k]==(act^(ok&(np.asarray(scores)>0))).tolist()
        if ph=='blind':
            for key in ('O','U','P','L','K'):
                expect=act.copy()
                for g0 in strata.values():
                    count=sum(row['send']['T'][j]!=bool(act[j]) for j in g0)
                    order=sorted(g0,key=row['expected_flip'][key].__getitem__,reverse=True)
                    expect[order[:count]]=~expect[order[:count]]
                assert expect.tolist()==row['send'][key+'eq']
        bl['probs']=probabilities
    def initial(row):
        book=bl['row'];ids=[book['ids'][j] for j in book['paid']];assert row['rids']==ids;wanted=set(ids);y=[];bill=Counter()
        assert set(bl['paths'])==set(bl['wanted'])
        for r,ps in bl['paths'].items():assert set(ps)==({None,(1,book['offer'][bl['sel'][r]])} if r in wanted else {None})
        ix=np.array(book['paid'],int)
        for j,r in zip(ix,ids):
            ps=bl['paths'][r];bg=ps[None];to=ps[1,book['offer'][j]];y.append(effect(bg['z'],to['z'],bl['g'][j]))
            bill.update(pairs=1,request_steps=len(to['tr']),base_steps=len(bg['tr']))
        assert y==row['u'] and bill==row['bill'];diag['shared_D4_support']+=len(y)
        u=np.array(y);return bl['x'][ix],bl['d'][ix],u,u-bl['pre'][ix]
    def lesson(row):
        assert row['wave']==w and row['bout']==b;book=bl['row'];tickets=book['tickets']
        union={z[k] for z in tickets for k in BUY};pset=set(bl['paths'])
        assert pset=={book['ids'][j] for j in union} and len(union)==row['unique']
        partial=len(bl['wanted'])-len(pset);assert partial==row['screen_only_steps']
        costs[ph]['screen_only_steps']+=partial
        ys={};length={}
        for j in union:
            r=book['ids'][j];ps=bl['paths'][r];req=(1,book['offer'][j]);assert set(ps)=={None,req}
            o=ps[None];a=ps[req];ys[j]=int(bl['sign'][j])*effect(o['z'],a['z'],bl['g'][j])
            length[j]=(len(o['tr']),len(a['tr']))
        diag.update(inquiry_waves=1,screened_consensus=int(bl['ok'].sum()),actual_unique_paired=len(union),groups=len(tickets))
        for k in BUY:
            ix=np.array([r[k] for r in tickets],int);y=np.array([ys[j] for j in ix],int);bill=row['arms'][k]
            assert bill['y']==y.tolist()
            hx,lx,yx=history[k]
            hx.append(bl['h'][ix]);lx.append(bl['base'][ix]);yx.append(y)
            hh,ll,dd=[np.concatenate(t0) for t0 in history[k]];W=Ws[k][w+1]
            # Check stationarity of the strictly convex objective on precisely this arm's paid labels.
            prob=soft(ll+hh@W);grad=hh.T@(prob-np.eye(3)[dd+1])+C['online_ridge']*W
            assert np.abs(grad).max()<1e-4+3e-7*len(dd) and bill['n']==len(dd)
            pair_steps=sum(sum(length[j]) for j in ix);op_steps=sum(length[j][0 if bl['act'][j] else 1] for j in ix)
            assert (bill['pair_steps'],bill['challenge_branch_steps'],bill['logical_steps'])==(pair_steps,op_steps,pair_steps+len(bl['wanted'])-len(ix))
            pr0=soft(bl['base']+bl['h']@Ws[k][w]);pr1=soft(bl['base']+bl['h']@W)
            for j in ix:
                outcome=ys[j];direction='withdraw' if bl['act'][j] else 'send'
                f0=bool(pr0[j,2]>pr0[j,0]);f1=bool(pr1[j,2]>pr1[j,0])
                diff=(int(f1)-int(f0))*outcome
                for key in (f'all/{k}',f'{direction}/{k}',f'wave{w}/{k}'):
                    acquired[key].update(tickets=1,found=int(outcome>0),harm=int(outcome<0),neutral=int(outcome==0),
                        pair_steps=sum(length[j]),opposite_steps=length[j][0 if bl['act'][j] else 1],
                        good_already_would_flip=int(outcome>0 and f0),good_previously_missed=int(outcome>0 and not f0),
                        unsafe_previously_would_flip=int(outcome<0 and f0),pre_conflicts=int((outcome>0 and not f0) or (outcome<0 and f0)),
                        post_same_ticket_better=int(diff>0),post_same_ticket_worse=int(diff<0),
                        pre_ticket_logloss_sum=float(-np.log(pr0[j,outcome+1])))
            acquired[f'all/{k}']['screen_and_pair_steps']+=bill['logical_steps']
        for k in ('U','P','L','K'):
            for g in tickets:
                l=g['T'];other=g[k];d=ys[l];v=ys[other]
                direct[f'all/T-{k}'].update(choices=1,different=int(l!=other),only_T_found=int(d>0 and v<=0),
                        only_other_found=int(v>0 and d<=0),discovery_gap=int(d>0)-int(v>0))
        if w:
            fy=np.array([ys[g['U']] for g in tickets],int)
            for k,(pre,post) in book['probes'].items():
                diff=np.asarray(post,int)-np.asarray(pre,int);value=diff*fy
                acquired[f'next_uniform/{k}'].update(checked=len(fy),changed=int((diff!=0).sum()),better=int((value>0).sum()),worse=int((value<0).sum()),net=int(value.sum()))
    def panel(row):
        book=bl['row'];ar=bl['arrival'];tot=Counter({k:0 for k in ORDER});bill=Counter()
        assert set(bl['paths'])==set(ar['ids']);tier=C['origins'][b]
        for v,r in enumerate(ar['ids']):
            z=bl['index'][r];j=bl['sel'].get(r);t=bl['slot'][z];ps=bl['paths'][r];g=bl['goal'][z]
            S=None if t<0 else play(t,bl['planned'][z] if t==0 else ar['planned'][v])
            req=None if j is None else (1,book['offer'][j]);assert S is None or j is None
            assert set(ps)=={None,req,S}
            use={k:(req if j is not None and acts[j] else S) for k,acts in book['send'].items()}
            if ph=='blind':use.update(keep=use[selected['all']],T_or_P=use[selected['T_or_P']],T_or_Z=use[selected['T_or_Z']])
            y=effect(ps[None]['z'],ps[req]['z'],g)
            vals={k:(y if j is not None and move is not None else 0) for k,move in use.items()}
            if j is not None:
                bill.update(pairs=1,alt_steps=len(ps[req]['tr']))
                for k in ORDER:tot[k]+=vals[k]-vals['Z']
            ok=j is not None and bl['ok'][j]
            d=bl['sign'][j]*y if ok else 0
            for k,move in use.items():
                value=vals[k]-vals['Z'];state=ps[move]['z']
                q=policies[f'{ph}/{tier}/{k}']
                q.update(tasks=1,eligible=int(j is not None),consensus=int(ok),opportunities=int(d>0),risks=int(d<0),
                    flip=int(move!=use['Z']),better=int(value>0),worse=int(value<0),net=value,both=int(state==3),
                    timely=int(bool(state&1)),intact=int(bool(state&2)),steps=len(ps[move]['tr']))
                if ok:
                    direction='withdraw' if bl['act'][j] else 'send'
                    q[direction+'_consensus']+=1;q[direction+'_possible']+=int(d>0);q[direction+'_flip']+=int(move!=use['Z'])
                    q[direction+'_better']+=int(value>0);q[direction+'_worse']+=int(value<0)
                    if k in bl['probs']:
                        p0=bl['probs'][k][j]
                        q['brier_sum']+=float(((p0-np.eye(3)[int(d)+1])**2).sum())
            if ph=='blind':
                comparisons=[('T',k) for k in ('Z','O','U','P','L','K','Ueq','Peq','Leq','Keq','Oeq','T3')]+[('U','U3'),('L','L3'),('keep','Z'),('T_or_Z','Z'),('T_or_P','P'),('keep','O')]
                for left,right in comparisons:
                    vv=vals[left]-vals[right]
                    pairs[f'{tier}/{left}-{right}'].update(diff=int(use[left]!=use[right]),better=int(vv>0),worse=int(vv<0),
                        net=vv,both=int(ps[use[left]]['z']==3)-int(ps[use[right]]['z']==3))
                if ok and vals['T']!=vals['O']:
                    key='learning_helps' if vals['T']>vals['O'] else 'learning_hurts'
                    if key not in examples:
                        examples[key]=dict(bout=b,root=r,consensus_sent=bool(bl['act'][j]),request=book['offer'][j],goal=g,
                            old_sent=use['O'] is not None,learned_sent=use['T'] is not None,base=ps[None]['z'],
                            actual_request=ps[req]['z'],flip_value=int(d),expectation_after_each_paid_wave=bl['T_path'][:,j].tolist())
        assert tot==row['relative'] and bill==row['bill'];return dict(tot)
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);ev=r['ev']
            if ev=='origin':assert r['i']==i and r['seed']==C['seed']+i
            elif ev=='open':assert bl is None;bl=opened(r)
            elif ev=='arrive':
                assert r['ids']==bl['wanted'] and not bl['paths'];bl.update(arrival=r,reached={v:z for z,v in enumerate(r['ids'])})
                for j,rid in enumerate(r['ids']):
                    h=bl['index'][rid];st=bl['slot'][h]
                    expected=0 if st==0 and bl['planned'][h]<0 else 1 if st==1 and r['planned'][j]<0 else -1
                    assert r['cohort'][j]==expected and r['nominal'][j]==r['obs'][j][1]
            elif ev in ('buy_seal','challenge_seal','panel_seal'):seal(r)
            elif ev=='path':
                rid=r['r'];assert 'row' in bl and ph==r['ph']
                ps=bl['paths'][rid];k=check_path(r,bl['op'][bl['index'][rid]],bl['arrival']['obs'][bl['reached'][rid]],ps)
                assert k not in ps and (k is None)==(not ps);ps[k]=r;costs[ph].update(episodes=1,steps=len(r['tr']))
            elif ev=='support':assert ph=='buy';supp=initial(r);bl=None;ph='challenge';w=0
            elif ev=='experience_update':
                assert ph=='challenge';lesson(r);bl=None;w+=1
                if w==C['waves']:ph='try'
            elif ev=='panel_end':
                assert r['ph']==ph and r['bout']==b;sums=panel(r);bl=None
                if ph=='try':tryout=sums;ph='selection'
                else:
                    bouts.append(dict(bout=b,tier=C['origins'][b],tryout=tryout,chosen=selected,blind=sums))
                    b+=1;ph='buy';selected=None
            elif ev=='retain':
                assert b==r['bout'] and ph=='selection' and r['relative']==tryout
                selected={k:max(v,key=tryout.__getitem__) for k,v in [('all',ORDER),('T_or_Z',('Z','T')),('T_or_P',('P','T'))]}
                assert r['chosen']==selected;strategy.update(k+'/'+v for k,v in selected.items());ph='blind'
            elif ev=='end':
                assert ph=='buy' and b==len(C['origins']) and bl is None
                for k in ('episodes','steps','screen_only_steps'):assert r['cost'][k]==sum(v[k] for v in costs.values())
                assert r['cost']['total_steps']==r['cost']['steps']+r['cost']['screen_only_steps']
            else:raise ValueError(ev)
    assert len({acquired['all/'+k]['tickets'] for k in BUY})==1
    return dict(source=i,hist={'ridge_fit_rows':fit['rows']},diag=diag,cost=costs,acquired=acquired,direct=direct,policy=policies,pairs=pairs,
                selection=strategy,bouts=bouts,examples=examples)
def main():
    n=read(R/'exit.json');assert n['complete']
    for z,h in read(R/'start.json')['pins'].items():assert hashlib.sha256((ROOT/z).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=C['workers']) as pool:rows=list(pool.map(verify,C['sources']))
    data={}
    for key in ('cost','acquired','direct','policy','pairs'):
        d=data[key]=defaultdict(Counter)
        for r in rows:
            for k,v in r[key].items():
                d[k].update(v);keys=k.split('/')
                if key=='policy':d[f'{keys[0]}/all/{keys[2]}'].update(v)
                elif key=='pairs':d['all/'+keys[1]].update(v)
    for key in ('selection','diag','hist'):
        d=data[key]=Counter()
        for r in rows:d.update(r[key])
    for k in ('episodes','steps','screen_only_steps'):assert n['cost'][k]==sum(v[k] for v in data['cost'].values())
    for k,v in data['policy'].items():assert v['net']==v['better']-v['worse'] and v['better']+v['worse']<=v['flip']
    with (E/'results.json').open('x',encoding='utf8') as f:json.dump(dict(native=n,pooled=data,sources=rows),f,indent=2,allow_nan=False)
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);cols=('tasks','eligible','consensus','opportunities','flip','better','worse','net','both','timely','intact','steps')
        w.writerow(['phase','anchor','arm',*cols])
        for k,v in data['policy'].items():w.writerow([*k.split('/'),*[v[c] for c in cols]])
    print('verified',n['cost'],dict(data['diag']))
if __name__=='__main__':main()
