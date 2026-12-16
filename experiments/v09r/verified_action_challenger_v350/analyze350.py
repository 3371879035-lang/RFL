"""Recalculate facts, candidate forecasts and the coverage/application split from saved paths."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys,csv,hashlib
E=Path(__file__).resolve().parent;R=E/'run1';ROOT=E.parents[2];P=E.parent/'learned_observation_timing_v349';V344=E.parent/'response_guided_retry_v344'
sys.path.insert(0,str(P))
from analyze349 import rd,save,stream,data,close,nn,model,tally,soft,TAB,I,dec,k_open,timing,xrows
import numpy as np
C=rd(E/'contract.json');AR='AU';B=C['block'];LAST=C['stages'][-1]
IDENT=np.eye(3)[np.repeat(np.arange(3),3)];VAL=np.array([-1.,0.,1.])
def value(z,y,g):
    return -1 if int(z)&~int(y) else int(bool(g&int(y)&~int(z)))
def relation(a,b,t):
    sa=tuple(x[2] for x in a);sb=tuple(x[2] for x in b)
    return 0 if sa==sb else 2 if sa[t]!=sb[t] else 1
def key(t,b):
    return None if b is None or int(t)<0 or int(b)<0 else (int(t),int(b))
def legal(k,b):
    return [j for j in range(4) if j not in (k,b)]
def stage(w,x,h,p0,k,g,t):
    z,f,d=model(w,x,h,p0,'O' if not t else 'S')
    d_all=(f[...,None]*np.einsum('nbzj,zjy->nbzy',d,I)+(1-f[...,None])*np.eye(4))*z[:,None,:,None]
    u=np.stack([np.einsum('nbzy,zyg->nbg',d_all,TAB==s) for s in (1,-1,0)],axis=-1)
    it=np.arange(len(k));u=u[it,:,g-1];score=u[...,0]-u[...,1];score[it,k]=-np.inf
    b=score.argmax(1);v=score[it,b].copy();score[it,b]=-np.inf;q=u[it,b]
    X=np.column_stack((x,h,np.full(len(k),t),g==1,g==2,np.eye(4)[b],q)).astype('f')
    L=np.repeat(np.log(np.maximum(q[:,[1,2,0]],1e-12)),3,axis=1).astype('f')
    return dict(b=b,k=k,r=score.argmax(1),adv=v,q=q,X=X,lp=L)

def decider(w,X,lp,k,b):
    n,_=nn(w,X);a=soft(n[:,:9]+lp)
    route=soft(n[:,9:117].reshape(-1,4,9,3));d=soft(n[:,117:].reshape(-1,4,9,2,3))
    joint=route[...,0,None]*IDENT+np.einsum('nbsg,nbsgy->nbsy',route[...,1:],d)
    pp=(a.reshape(-1,3,3).sum(2)@VAL);pq=np.einsum('ns,nbsy,y->nb',a,joint,VAL)
    f=joint[...,2].copy();f[...,6:]=0.
    prob=np.einsum('nbs,ns->nb',f,a);ix=np.arange(len(k));prob[ix,k]=-np.inf;prob[ix,b]=-np.inf
    alt=prob.argmax(1)
    return a,pp,pq,alt,f,route,joint

def policies(snaps,s,stages,t):
    b=s['b'];k=s['k'];r=s['r'];v0=s['adv'];ix=np.arange(len(k));o={'P':b if not t else np.where(v0>0,b,-1)};preds={}
    for j in stages:
        for a in AR:
            p0,u,v,alt,f,route,joint=decider(snaps[a][j],s['X'],s['lp'],k,b);preds[a,j]=(p0,u,v,alt,f,route,joint)
            ids=np.column_stack((np.full(len(k),-1),b,alt))
            o[a+str(j)]=ids[ix,np.column_stack((np.zeros(len(k)),u,v[ix,alt])).argmax(1)]
            if j==LAST:
                o[a+'c']=alt
                if a=='A':
                    o['S']=np.where(u>0,b,-1)
                    ids[:,2]=r;o['R']=ids[ix,np.column_stack((np.zeros(len(k)),u,v[ix,r])).argmax(1)]
    return o,preds

def analyze(i):
    out=defaultdict(dict);S=defaultdict(Counter);blocks=[];block=None;origin=None;keep=None;end=None;seen=set()
    for v in stream(R/f'{i}.jsonl.gz'):
        e=v['ev'];r=v.get('r')
        if e=='origin':origin=v
        elif e in ('root_open','early_seal'):
            ids=v['ids'];assert not (set(ids)&seen) and len(ids)==len(set(ids))
            ph=v['ph'];assert not ph.startswith('held') or keep is not None
            seen.update(ids);block=dict(ph=ph,open=v,ix={r0:j for j,r0 in enumerate(ids)},diag={});blocks.append(block)
        elif e in ('practice_seal','arrival_seal'):
            assert all(r0 not in out for r0 in block['ix']);block['arrival']=v
        elif e=='trial_seal':
            assert block['ph'] in ('memory','practice') and set(block['ix'])=={s['r'] for s in v['rows']}
            ent=block['open'];ar=block['arrival']
            assert all(set(out[r0])=={None,(ent['slot'][j],ar['b'][j])} for r0,j in block['ix'].items())
            block['orders']={p['r']:p for p in v['rows']}
        elif e=='held_trial_seal':
            ent=block['open'];j=block['ix'][r];t=ent['slot'][j];b=(ent,block['arrival'])[t]['primary'][j]
            assert block['ph'].startswith('held') and set(out[r])=={None,(t,b)}
            block['diag'][r]=v
        elif e=='path':
            j=block['ix'][r];rc=v['rc'];ph=v['ph'];op=block['open']['open'][j];reach=block['arrival']['arrived'][j]
            t=rc['t'];tk=None if v['slot'] is None else tuple(v['slot']);tr=v['tr'];b=rc['b']
            assert ph==block['ph'] and ((t==1 and b is None) if tk is None else t in (0,1) and tk==(t,b))
            assert [tr[0][0],tr[0][1]]==op and tr[t][:3]==[rc['x'],rc['k'],rc['executed']]
            assert rc['submitted']==(rc['k'] if b is None else b) and b!=rc['k']
            assert all(s[0][0]==t0 for t0,s in enumerate(tr))
            if t==1:
                assert [rc['x'],rc['k']]==reach
                if b is not None:assert tr[:1]==out[r][None]['tr'][:1]
            z=int(not any(s[7] for s in tr) and not any(tr[-1][8]))+2*int(not any(s[6] for s in tr));assert z==v['z']
            if ph in ('memory','practice') and b is not None:
                assert t==block['open']['slot'][j]
                if 'orders' not in block:assert b==block['arrival']['b'][j]
                else:assert b in block['orders'][r]['A'] or b in block['orders'][r]['U']
            if ph.startswith('held') and b is not None:
                t0=block['open']['slot'][j]
                if t0>=0 and (t,b)!=(t0,(block['open'],block['arrival'])[t0]['primary'][j]):
                    op0,ar0=block['open'],block['arrival']
                    p=(t0,(op0,ar0)[t0]['primary'][j]);assert p in out[r]
                    gg=op0['goal'][j];z0=out[r][None]['z'];zp=out[r][p]['z']
                    if not z0&gg and value(z0,zp,gg)!=1:assert r in block['diag']
            assert tk not in out[r];out[r][tk]=v;S['physical/'+ph].update(episodes=1,steps=len(tr))
        elif e=='fit':
            assert 'orders' in block and v['step']==block['open']['step'];block['fit']=v
        elif e=='keep':
            assert block['ph']=='validation_tight' and keep is None;keep=v
        elif e=='end':end=v
    assert origin and keep and end and len(out)==len(seen)
    bill={a:Counter() for a in AR}
    def buy(r,k,a=AR):
        path=out[r][k]
        for s in a:bill[s].update(episodes=1,steps=len(path['tr']))
    seed=C['seed']+i;rng=np.random.default_rng(seed*67+1);rnd=np.random.default_rng(seed*67+2)
    pre=data(V344/'run1'/f'{i}_common.npz');actor=[data(P/'run1'/f'{i}_actor_{a}.npz') for a in 'NW'];timer=data(P/'run1'/f'{i}_A_4608.npz')
    snaps={a:{t:data(R/f'{i}_{a}_{t}.npz') for t in C['stages']} for a in AR};total={a:0 for a in ('K','P','B',*AR)};examples={}
    for row in blocks:
        ph=row['ph'];o=row['open'];w=row['arrival'];rr=o['ids'];ts=np.asarray(o['slot']);op=o['open'];arr=w['arrived']
        x=xrows(op,op);x1=xrows(op,arr);h,z=nn(pre,x[:,:11]);pri=h[:,:4];p=soft(pri);g=np.where(p[:,0]+p[:,2]>=p[:,0]+p[:,1],1,2)
        assert g.tolist()==o['goal']
        k0=np.asarray([r[1] for r in op]);k1=np.asarray([r[1] for r in arr])
        e=stage(actor[0],x,z,pri,k0,g,0);l=stage(actor[1],x1,z,pri,k1,g,1)
        if ph in ('memory','practice'):
            warm=ph=='memory';assert np.array_equal(ts,(np.arange(len(rr))//3)%2)
            p=np.where(ts>0,l['b'],e['b']);r0=np.where(ts>0,l['r'],e['r']);k=np.where(ts>0,k1,k0)
            assert p.tolist()==w['b'] and r0.tolist()==w['r']
            opts=[legal(kk,pp) for kk,pp in zip(k,p)];ord1=[]
            for a in opts:ord1.append(int(rng.choice(a)) if not warm and rng.random()<C['ordinary'] else None)
            assert ord1==w['ordinary'];stage0=o['step']-B
            if not warm and stage0 in C['stages']:
                X=np.where(ts[:,None]>0,l['X'],e['X']);L=np.where(ts[:,None]>0,l['lp'],e['lp'])
                h_pred=decider(snaps['A'][stage0],X,L,k,p)[4]
            else:h_pred=None
            for j,r in enumerate(rr):
                t=int(ts[j]);z0=out[r][None]['z'];v0=out[r][t,int(p[j])];u=value(z0,v0['z'],int(g[j]));c=relation(out[r][None]['tr'],v0['tr'],t)
                if c==0:assert out[r][None]['tr']==v0['tr']
                i0=(u+1)*3+c;d=row['orders'][r];want=not(z0&g[j]) and u<1
                assert d['eligible']==want and d['anchor']==i0 and d['ord']==ord1[j]
                buy(r,None);buy(r,(t,int(p[j])))
                a=opts[j]
                if warm:ch={'A':a,'U':a};wt={'A':[1.,1.],'U':[1.,1.]}
                elif want:
                    nr=rng.permutation(a).tolist();un=int(rng.choice(a));coin=bool(rng.random()<C['blind'])
                    assert d['tie']==nr and d['un']==un and d['blind']==coin
                    if h_pred is not None:close(h_pred[j,a,i0],d['prediction'])
                    fav=max(nr,key=lambda b:d['prediction'][a.index(b)]);assert fav==d['fav']
                    ch={s:[ord1[j]] for s in AR} if ord1[j] is not None else dict(A=[un if coin else fav],U=[un])
                    rate=C['ordinary']/2+(1-C['ordinary'])*(C['blind']/2+(1-C['blind'])*(ch['A'][0]==fav))
                    wt=dict(A=[.5/rate],U=[1.])
                elif ord1[j] is not None:ch={a0:[ord1[j]] for a0 in AR};wt={a0:[1/C['ordinary']] for a0 in AR}
                else:ch={a0:[] for a0 in AR};wt={a0:[] for a0 in AR}
                assert set(out[r])=={None,(t,int(p[j])),*[(t,int(a)) for a in set(ch['A']+ch['U'])]}
                if not warm:S['practice/count'].update(n=1,ordinary=int(ord1[j] is not None),eligible=int(want),bought=int(bool(ch['A'])),different=int(ch['A']!=ch['U']))
                for arm in AR:
                    assert d[arm]==ch[arm] and d['weights'][arm]==wt[arm]
                    for b in ch[arm]:
                        buy(r,(t,b),arm);y=out[r][t,b];rel=relation(v0['tr'],y['tr'],t);yy=value(z0,y['z'],int(g[j]))
                        if not rel:assert v0['tr']==y['tr'] and u==yy
                        if not warm:
                            S['practice/path/'+arm].update(n=1,rescue=int(yy==1),harm=int(yy==-1),nonalias=int(rel!=0),slow=int(rel==1),new_rescue=int(u<1 and yy==1))
            assert all(bill[a]==row['fit']['bill'][a] for a in AR);S['audit'].update(train_roots=len(rr))
            continue

        held=ph.startswith('held');tier=ph.split('_')[-1];ck=C['stages'] if held else (LAST,)
        timer_X=np.column_stack((x[:,:11],z,g==1,g==2,np.eye(4)[e['b']],e['q'])).astype('f')
        d=timing(timer,timer_X)[0]-1;assert np.array_equal(d,ts)
        early,early_f=policies(snaps,e,ck,0);late,late_f=policies(snaps,l,ck,1)
        ancestor=k_open(i,origin,x,z,pri,k0,pre);assert ancestor==o['ancestor']
        for ss,v,tp,t in [(e,early,o,0),(l,late,w,1)]:
            assert ss['b'].tolist()==tp['primary'] and ss['r'].tolist()==tp['runner']
            obs=tp['early' if t==0 else 'late']
            assert obs=={a:v0.tolist() for a,v0 in v.items()};S['audit'].update(sealed_decisions=len(rr)*len(v))
        for j,r in enumerate(rr):
            t=int(ts[j]);z0=out[r][None]['z'];gg=int(g[j])
            actual={a:key(t,v0[j]) for a,v0 in (early if t<=0 else late).items()}
            K=actual['P'] if origin['K349']=='A' else key(0,ancestor[j]) if origin['K349']=='K' else None
            actual.update(B=None,K=K)
            if not held:
                assert set(out[r])=={actual[a] for a in ('B','K','P','A'+str(LAST),'U'+str(LAST))}
                for a in total:
                    if a=='B':continue
                    q=actual[a+str(LAST)] if a in AR else actual[a];total[a]+=value(z0,out[r][q]['z'],gg)
                    if a in AR:
                        for v0 in (q,K,None,actual['P']):buy(r,v0,a)
                continue
            ss=(e,l)[t] if t>=0 else None
            prefkey=None;choices=[];request={}
            if t>=0:
                bb=int(ss['b'][j]);kk=int(ss['k'][j]);runner=int(ss['r'][j]);prefkey=(t,bb);choices=legal(kk,bb);y=out[r][prefkey]
                u=value(z0,y['z'],gg);r0=relation(out[r][None]['tr'],y['tr'],t);state=(u+1)*3+r0
                if r0==0:assert out[r][None]['tr']==y['tr']
                zc={b0:value(z0,out[r][t,b0]['z'],gg) for b0 in choices};oracle=max([u,0,*zc.values()])
                important=not(z0&gg) and u<1
                S['held/coverage/'+tier].update(n=1,full=int(oracle==1),primary=int(u==1),primary_alias=int(r0==0),
                    can_add=int(u<1 and oracle>0),original=int(value(z0,out[r][actual['P']]['z'],gg)==1))
                for a in ('A','U','R'):
                    second=runner if a=='R' else actual[a+'c'][1];sure=zc[second]
                    v0=relation(y['tr'],out[r][t,second]['tr'],t)
                    S['held/coverage/'+tier+'/'+a].update(n=1,covered=int(max(u,sure)==1),added=int(u<1 and sure==1),
                        alias=int(v0==0),same_tick_only=int(v0==1))
                S['held/challenger_pair/'+tier].update(n=1,both=int(u<1 and zc[actual['Ac'][1]]==zc[runner]==1),
                    only_A=int(u<1 and zc[actual['Ac'][1]]==1 and zc[runner]!=1),
                    only_R=int(u<1 and zc[actual['Ac'][1]]!=1 and zc[runner]==1),
                    different=int(actual['Ac'][1]!=runner))
                pred=(early_f,late_f)[t]['A',LAST];fa=pred[4];fp=pred[0];posterior=fp[j,state//3*3:state//3*3+3];ss0=fa[j,:,state//3*3:state//3*3+3]@(posterior/posterior.sum())
                if important:
                    assert row['diag'][r]['anchor']==state
                    request=dict(F=max(choices,key=lambda b0:(fa[j,b0,state],-b0)),T=max(choices,key=lambda b0:(ss0[b0],-b0)),X=actual['Ac'][1],U=int(rnd.choice(choices)),R=runner)
                    assert row['diag'][r]['options']==request
                    for a,b0 in request.items():
                        c0=relation(y['tr'],out[r][t,b0]['tr'],t)
                        vv=zc[b0];S['challenge/'+tier+'/'+a].update(n=1,rescue=int(vv==1),harm=int(vv==-1),same_path=int(c0==0),same_now_only=int(c0==1))
                    for a in 'TXUR':
                        s0,s1=zc[request['F']],zc[request[a]]
                        S['challenge/paired/'+tier+'/F-'+a].update(n=1,different=int(request['F']!=request[a]),
                            only_full=int(s0==1 and s1!=1),only_other=int(s0!=1 and s1==1),
                            better=int(s0>s1),worse=int(s0<s1),net=s0-s1)
                else:assert r not in row['diag']
                for b0 in choices:
                    if relation(y['tr'],out[r][t,b0]['tr'],t)==0:assert out[r][t,b0]['tr']==y['tr']
                    route=pred[5][j,b0,state]
                    got=relation(y['tr'],out[r][t,b0]['tr'],t)
                    S['model/route/'+tier].update(n=1,correct=int(got==route.argmax()),alias=int(got==0),late_only=int(got==1))
            else:assert r not in row['diag']
            comp={*actual.values()}
            if t>=0:comp|={(t,b0) for b0 in choices}|{prefkey}
            ex={ (t,b0) for t,k in [(0,k0[j]),(1,k1[j])] for b0 in range(4) if b0!=k} if j%C['oracle_stride']==0 else set()
            assert set(out[r])==comp|ex
            for a in AR:
                ar=keep['keep'][a];actual[a+'_kept']=actual[ar+str(LAST) if ar==a else ar]
            score={}
            for a,b0 in actual.items():
                if a in ('Ac','Uc'):continue
                x=out[r][b0];y=x['z'];stats=tally(z0,y,gg if b0 is not None else 0)
                stats.update(physical=int(tuple(s[2] for s in x['tr'])!=tuple(s[2] for s in out[r][None]['tr'])),strict=int(z0!=y and y&z0==z0))
                score[a]=stats;S['held/'+tier+'/'+a].update(stats)
            for a,b0 in [('A'+str(LAST),'U'+str(LAST)),('A'+str(LAST),'S'),('A'+str(LAST),'R'),('A'+str(LAST),'P'),('A_kept','K'),('A_kept','U_kept')]:
                sa,sb=score[a],score[b0];diff=sa['net']-sb['net']
                S['paired/'+tier+'/'+a+'-'+b0].update(n=1,better=int(diff>0),worse=int(diff<0),net=diff,both=sa['both']-sb['both'],different=int(actual[a]!=actual[b0]),
                    physical=int(relation(out[r][actual[a]]['tr'],out[r][actual[b0]]['tr'],0)!=0))
            if t>=0:
                first_value=value(z0,out[r][prefkey]['z'],gg)
                follows=actual['A'+str(LAST)]==actual['Ac']
                S['held/deploy/'+tier].update(n=1,challenger=int(follows),challenger_rescues=int(follows and score['A'+str(LAST)]['rescue']==1),
                    challenger_bad=int(follows and score['A'+str(LAST)]['harm']==1),rescues_first_could_not=int(follows and first_value<1 and score['A'+str(LAST)]['rescue']==1))
                for a in AR:
                    choose=actual[a+str(LAST)]
                    if choose is None:continue
                    f,_,_,_,_,_,Y=(early_f,late_f)[t][a,LAST]
                    p=f[j].reshape(3,3).sum(1) if choose==prefkey else f[j]@Y[j,choose[1]]
                    met=score[a+str(LAST)]
                    S['calibration/'+tier+'/'+a+'/'+('primary' if choose==prefkey else 'challenger')].update(
                        n=1,expected_rescue=float(p[2]),expected_harm=float(p[0]),rescue=met['rescue'],harm=met['harm'])
                b0=actual['Ac'];rel=relation(out[r][prefkey]['tr'],out[r][b0]['tr'],t);alt_value=value(z0,out[r][b0]['z'],gg)
                for label,ok in [('new_rescue',follows and first_value<1 and alt_value==1),('adopted_wrong',follows and alt_value<first_value),('not_adopted',not follows and alt_value==1 and first_value!=1)]:
                    pp=tier+'/'+label
                    if ok and pp not in examples:examples[pp]=dict(r=int(r),at=t,g=gg,before=z0,primary=list(prefkey),actual_primary=out[r][prefkey]['z'],answer=list(b0),actual_answer=out[r][b0]['z'],relation=rel,used=follows)
            if ex:
                full=max(0,*[value(z0,out[r][ky]['z'],gg) for ky in ex])
                slot=max(0,*[value(z0,out[r][ky]['z'],gg) for ky in ex if ky[0]==t]) if t>=0 else 0
                pair=max(0,*[value(z0,out[r][ky]['z'],gg) for ky in (prefkey,actual['Ac'])])
                sent=score['A'+str(LAST)]['net']
                assert full>=slot>=pair>=sent
                S['oracle/'+tier].update(n=1,available=full,within_slot=slot,primary=value(z0,out[r][prefkey]['z'],gg)==1,
                    pair=pair,deployed=sent,unknown_slot=full-slot,nomination=slot-pair,application=pair-sent)
    assert total==keep['values'] and keep['keep']==end['keep']=={a:max(('K','P','B',a),key=total.get) for a in AR}
    assert all(bill[a]==end['bill'][a] for a in AR)
    assert sum((x for k,x in S.items() if k.startswith('physical/')),Counter())==end['cost']
    return dict(i=i,world=origin['world'],keep=keep['keep'],bill=bill,cost=end['cost'],stats=S,examples=examples)
def main():
    native=rd(R/'exit.json');assert native['complete'] and all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in rd(R/'start.json')['pins'].items())
    with ProcessPoolExecutor(max_workers=C['workers']) as p:rows=list(p.map(analyze,C['sources']))
    S=defaultdict(Counter);bill=defaultdict(Counter)
    for row in rows:
        for k,s in row['stats'].items():S[k].update(s)
        for a,b in row['bill'].items():bill[a].update(b)
    assert sum((Counter(row['cost']) for row in rows),Counter())==native['cost']
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);cols=('n','sent','physical','rescue','harm','net','strict','both','timely','intact');w.writerow(['tier','arm',*cols])
        for section in ('near','tight','combined'):
            for key in ('B','K','P','S','R','A_kept','U_kept',*[a+str(t) for t in C['stages'] for a in AR]):
                row=Counter()
                for tier in ('near','tight') if section=='combined' else (section,):row.update(S['held/'+tier+'/'+key])
                w.writerow([section,key,*[row[k] for k in cols]])
    save(E/'results.json',dict(native=native,bill=bill,pooled=S,sources=rows));print('verified',native['cost'],dict(S['audit']),flush=True)
if __name__=='__main__':main()
