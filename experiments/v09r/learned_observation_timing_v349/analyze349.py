"""Stored trajectories only: verify honest timing, estimate what was gained or missed."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys,csv,hashlib
E=Path(__file__).resolve().parent;ROOT=E.parents[2];R=E/'run1';P=E.parent/'reached_feedback_scope_v348';V347=E.parent/'scoped_contrast_feedback_v347';V346=E.parent/'transfer_feedback_learner_v346';V344=E.parent/'response_guided_retry_v344';V343=E.parent/'owner_referral_v343'
sys.path.insert(0,str(P))
from analyze348 import rd,save,stream,data,close,nn,model,tally,predictions,policy,soft,TAB,I,dec,prior_decision,matrix
import numpy as np
C=rd(E/'contract.json');AR='AU';B=C['block'];LAST=C['stages'][-1]
OFF=np.eye(3,dtype=bool)==0
DF=np.arange(3)[None,:]-np.arange(3)[:,None]
G=np.arange(-1,2)
def value(z,y,g):
    return -1 if int(z)&~int(y) else int(bool(g&int(y)&~int(z)))
def pot(t,b):
    return None if b is None else (t,int(b))
def xrows(opening,arrived):
    m=np.eye(4,dtype='f')
    return np.stack([np.r_[np.tanh(np.asarray(op[1:8],dtype='f')/4),m[k],m[k1],np.tanh(np.asarray(x[1:8],dtype='f')/4),m[x[8]],np.zeros(16,dtype='f')] for (op,k),(x,k1) in zip(opening,arrived)])
def probs(w,x,h,p,k,g,mode):
    z,r,d=model(w,x,h,p,mode)
    cond=(r[...,None]*np.einsum('nbzj,zjy->nbzy',d,I)+(1-r[...,None])*np.eye(4))*z[:,None,:,None]
    f=np.stack([np.einsum('nbzy,zyg->nbg',cond,TAB==s) for s in (1,-1,0)],axis=-1)
    lo=np.arange(len(g));f=f[lo,:,g-1];dg=f[...,0]-f[...,1];dg[lo,k]=-np.inf
    b=dg.argmax(1);return b,f[lo,b,:],dg[lo,b]
def advice(b,adv):
    return [int(v) if u>0 else None for v,u in zip(b,adv)]
def timing(w,x):
    o,_=nn(w,x);a=1/(1+np.exp(-o[:,4]));l=soft(o[:,5:8]);m=soft(o[:,8:])
    p=np.zeros((len(x),3,3),dtype=x.dtype);p[:,OFF]=a[:,None]*m;p[:,~OFF]=(1-a[:,None])*l
    q=m[:,DF[OFF]>0].sum(1);v=m[:,DF[OFF]<0].sum(1)
    x0=-a*(q*np.log(np.maximum(q,1e-12))+v*np.log(np.maximum(v,1e-12)))
    n=p.sum(2)@G;w=p.sum(1)@G
    return np.column_stack((np.zeros(len(n)),n,w)).argmax(1),x0,p
def k_open(i,origin,x,h,p0,k,pre):
    rr=x[:,:11];ans=np.full(len(k),None)
    if origin['K347']=='A':
        old=data(V347/'run1'/f'{i}_A_4608.npz')
        return [dec(v) for v in policy(predictions(rr,k,old,pre),old['w'],k).argmax(1)]
    if origin['K347']!='K':return ans.tolist()
    if origin['K346']=='L':
        old=data(V346/'run1'/f'{i}_student_2304.npz');basis=data(V346/'run1'/f'{i}_basis.npz')
        f=np.column_stack((np.ones(len(k)),(np.column_stack((rr,h))-basis['mean'])@basis['proj']))
        out,_=nn(pre,rr);pz=soft(out[:,:4]);cy=soft(out[:,4:].reshape(-1,4,4,4))
        q=np.einsum('nz,nbzy,zyg->nbg',pz,cy,TAB)
        return [dec(v) for v in matrix(q,f,old['L_beta'],k).argmax(1)]
    if origin['K346']!='K':return ans.tolist()
    if origin['older']=='F':p=V344/'run1'/f'{i}_F_opening.npz';q=V344/'run1'/f'{i}_F_verify.npz'
    elif origin['older']=='K' and rd(V343/'run1'/f'{i}.json')['kept']['D']:p=V343/'run1'/f'{i}_D_final.npz';q=V343/'run1'/f'{i}_D_verify.npz'
    else:return ans.tolist()
    k0,_=prior_decision(p,rr,k,cal=q);return advice(k0['b'],k0['q'][:,0]-k0['q'][:,1])

def analyze(i):
    S=defaultdict(Counter);out=defaultdict(dict);seals=[];block=None;end=None;origin=None;keep=None;frozen=False;seen=set()
    for l in stream(R/f'{i}.jsonl.gz'):
        ev=l['ev'];r=l.get('r')
        if ev=='origin':origin=l
        elif ev in ('actor_start','timing_seal','early_seal'):
            ph='timing' if ev=='timing_seal' else l['ph']
            assert not (set(l['ids'])&seen) and len(l['ids'])==len(set(l['ids']))
            assert not ph.startswith('held') or keep
            assert ev=='actor_start' or frozen
            seen.update(l['ids']);block=dict(ph=ph,entry=l,rindex={r0:j for j,r0 in enumerate(l['ids'])});seals.append(block)
        elif ev in ('actor_reached','timing_reached','wait_seal'):
            assert all(r0 not in out for r0 in block['entry']['ids'])
            block['arrival']=l
        elif ev=='path':
            assert 'arrival' in block and l['ph']==block['ph'] and r in block['rindex']
            j=block['rindex'][r];op=block['entry']['open'][j];now=block['arrival']['arrived'][j]
            p=None if l['slot'] is None else tuple(l['slot']);tr=l['tr'];rc=l['rc'];t=rc['t']
            assert t in (0,1) and (t==1 and rc['b'] is None if p is None else p==(t,rc['b']))
            assert [tr[0][0],tr[0][1]]==op and tr[t][:3]==[rc['x'],rc['k'],rc['executed']]
            assert rc['submitted']==(rc['k'] if rc['b'] is None else rc['b']) and rc['b']!=rc['k']
            assert all(x[0][0]==k for k,x in enumerate(tr))
            if t==1:
                assert [rc['x'],rc['k']]==now
                if p is not None:assert tr[:1]==out[r][None]['tr'][:1]
            calc=int(not any(x[7] for x in tr) and not any(tr[-1][8]))+2*int(not any(x[6] for x in tr));assert calc==l['z']
            assert p not in out[r];out[r][p]=l;S['physical/'+l['ph']].update(episodes=1,steps=len(tr))
        elif ev in ('actor_fit','timing_fit'):
            assert all(r0 in out for r0 in block['entry']['ids']) and l['step']==block['entry']['step']
            block['fit']=l
        elif ev=='frozen_actors':
            assert 'fit' in block and block['ph']=='actors';frozen=True
        elif ev=='keep':
            assert block['ph']=='validation_tight' and keep is None;keep=l
        elif ev=='end':end=l
    assert end and keep and origin and frozen and len(out)==len(seen)
    bill={a:Counter() for a in AR};rng=[np.random.default_rng((C['seed']+i)*43+j) for j in (1,2,3)]
    def pay(r,key,a=AR):
        path=out[r][key]
        for b in a:bill[b].update(episodes=1,steps=len(path['tr']))
    state={a:{t:data(R/f'{i}_{a}_{t}.npz') for t in C['stages']} for a in AR}
    actor={a:data(R/f'{i}_actor_{a}.npz') for a in 'NWD'}
    pre=data(V344/'run1'/f'{i}_common.npz');ballot={a:0 for a in ('B','K','A','U')};examples={};fixed=dict.fromkeys(('B','E','W','D'),0)
    for bk in seals:
        ph=bk['ph'];l=bk['entry'];rr=l['ids'];w=bk['arrival'];op=l['open'];arr=w['arrived'];n=len(rr)
        x=xrows(op,op);x1=xrows(op,arr);ko=np.array([p[1] for p in op]);kt=np.array([p[1] for p in arr]);prior,h=nn(pre,x[:,:11]);p0=prior[:,:4];p=soft(p0)
        g=np.where(p[:,0]+p[:,2]>=p[:,0]+p[:,1],1,2)
        if ph in ('memory','actors'):
            full=ph=='memory'
            a0=[[b for b in range(4) if b!=k] if full else [int((k+rng[0].integers(1,4))%4)] for k in ko]
            a1=[[b for b in range(4) if b!=k] if full else [int((k+rng[0].integers(1,4))%4)] for k in kt]
            assert l['early']==a0 and w['late']==a1
            for j,r in enumerate(rr):
                keys={None,*[(0,t) for t in a0[j]],*[(1,t) for t in a1[j]]}
                assert set(out[r])==keys
                S['audit'].update(actor_roots=1)
                for k in keys:pay(r,k)
            assert all(bill[a]==bk['fit']['bill'][a] for a in AR)
            continue
        b,q,qa=probs(actor['N'],x,h,p0,ko,g,'O');b1,_,u=probs(actor['W'],x1,h,p0,kt,g,'S');wait=advice(b1,u)
        assert g.tolist()==l['g']
        xx=np.column_stack((x[:,:11],h,g==1,g==2,np.eye(4)[b],q)).astype('f')
        if ph=='timing':
            assert b.tolist()==l['now'];groups=defaultdict(list)
            for j,(k,g0) in enumerate(zip(ko,g)):groups[int(k),int(g0)].append(j)
            def pool():
                for key,seq in sorted(groups.items()):
                    rng[1].shuffle(seq)
                    for off in range(0,len(seq),2):yield key,seq[off:off+2]
            orders=l['groups'];assert len(orders)==sum((len(s)+1)//2 for s in groups.values())
            rows={a:{} for a in AR};step=l['step'];t0=step-B
            val=timing(state['A'][t0],xx)[1] if t0 in C['stages'] else None
            for (cond,jj),line in zip(pool(),orders):
                assert line['topic']==list(cond) and line['pool']==jj
                prob=line['priority']
                if val is not None:close(val[jj],prob)
                favored=max(rng[1].permutation(jj).tolist(),key=lambda j:prob[jj.index(j)]);uniform=int(rng[1].choice(jj));blind=bool(rng[1].random()<C['active_blind'])
                A=uniform if blind else favored;assert line['A']==A and line['U']==uniform and line['favored']==favored and line['blind']==blind
                wt=(1/len(jj))/(C['active_blind']/len(jj)+(1-C['active_blind'])*(A==favored));assert wt==line['w']
                rows['A'][A]=wt;rows['U'][uniform]=1.
                S['practice/selection'].update(n=1,diff=int(A!=uniform),single=int(len(jj)==1))
            for j,r in enumerate(rr):
                z=out[r][None]['z'];pay(r,None)
                bought=[a for a in AR if j in rows[a]]
                t0,t1=(0,int(b[j])),pot(1,wait[j])
                if not bought:
                    assert w['wait'][j] is None and set(out[r])=={None};continue
                assert w['wait'][j]==wait[j] and set(out[r])=={None,t0,t1}
                delta=value(z,out[r][t1]['z'],int(g[j]))-value(z,out[r][t0]['z'],int(g[j]))
                for a in bought:
                    pay(r,t0,a);pay(r,t1,a)
                    S['practice/actual/'+a].update(n=1,wait_better=int(delta>0),now_better=int(delta<0),tie=int(delta==0),declines=int(t1 is None),delta=delta,nonzero=int(delta!=0))
            assert all(bill[a]==bk['fit']['bill'][a] for a in AR);S['audit'].update(practice_roots=n)
            continue

        held=ph.startswith('held');tier=ph.split('_')[-1]
        bd,_,ud=probs(actor['D'],x1,h,p0,kt,g,'O');masked=advice(bd,ud);early=advice(b,qa)
        assert b.tolist()==l['N'] and wait==w['W'] and masked==w['D'] and early==l['E']
        assert k_open(i,origin,x,h,p0,ko,pre)==l['K']
        finals={}
        for j in C['stages'] if held else (LAST,):
            for a in AR:
                act,_,p=timing(state[a][j],xx)
                assert act.tolist()==l['schedule'][a+str(j)]
                if j==LAST:finals[a]=p
                S['audit'].update(sealed_timing_choices=n)
        if held:
            yoke=l['schedule']['A'+str(LAST)].copy();gg=defaultdict(list)
            for j,(k,g0) in enumerate(zip(ko,g)):gg[int(k),int(g0)].append(j)
            for st,js in sorted(gg.items()):
                code=rng[2].permutation([yoke[j] for j in js]).tolist()
                for j,v in zip(js,code):yoke[j]=v
            assert yoke==l['schedule']['M']
        for j,r in enumerate(rr):
            z=out[r][None]['z'];g0=int(g[j]);now=(0,int(b[j]));wt=pot(1,wait[j]);dt=pot(1,masked[j])
            K=pot(0,l['K'][j]);E0=pot(0,early[j]);raw={(t,c) for t,k in [(0,ko[j]),(1,kt[j])] for c in range(4) if c!=k} if held and j%C['oracle_stride']==0 else set()
            assert set(out[r])=={None,now,wt,dt,K}|raw
            test={a:sc[j] for a,sc in l['schedule'].items()}
            choose={a:(None,now,wt)[k] for a,k in test.items()};choose.update(B=None,K=K,E=E0,W=wt,D=dt,N=now)
            if not held:
                for a in fixed:fixed[a]+=value(z,out[r][choose[a]]['z'],g0)
                for a in ('K',*AR):
                    slot=choose[a if a=='K' else a+str(LAST)];ballot[a]+=value(z,out[r][slot]['z'],g0)
                    if a in AR:
                        for q0 in (slot,K,None):pay(r,q0,a)
                continue
            qa=test['A'+str(LAST)];qu=test['U'+str(LAST)]
            choose['J']=choose[max(fixed,key=fixed.get)]
            choose['A_masked']=(None,now,dt)[qa]
            for a in AR:
                ar=keep['keep'][a];choose[a+'_kept']=choose[a+str(LAST) if ar==a else ar]
            report={}
            for key,slot in choose.items():
                y=out[r][slot]['z'];s=tally(z,y,g0 if slot is not None else 0)
                tr0=out[r][None]['tr'];tr1=out[r][slot]['tr']
                s.update(strict=int(z!=y and (z&y)==z),physical=int(tuple(x[2] for x in tr0)!=tuple(x[2] for x in tr1)))
                if key in test:
                    s.update(now=int(test[key]==1),wait=int(test[key]==2),declined=int(test[key]==2 and wt is None))
                report[key]=s;S['held/'+tier+'/'+key].update(s)
            for aa,bb in [('A'+str(LAST),'U'+str(LAST)),('A'+str(LAST),'M'),('A'+str(LAST),'E'),('A'+str(LAST),'W'),('A'+str(LAST),'J'),('A'+str(LAST),'A_masked'),('W','D'),('A_kept','K'),('A_kept','U_kept'),('A_kept','J')]:
                a0=report[aa];a1=report[bb];d=a0['net']-a1['net']
                S['paired/'+tier+'/'+aa+'-'+bb].update(n=1,better=int(d>0),worse=int(d<0),tie=int(d==0),net=d,both=a0['both']-a1['both'],
                    changed_plan=int(choose[aa]!=choose[bb]),physical=int(tuple(x[2] for x in out[r][choose[aa]]['tr'])!=tuple(x[2] for x in out[r][choose[bb]]['tr'])))
            vn=report['N']['net'];vw=report['W']['net'];vm=report['D']['net'];d=vw-vn
            S['timing/opportunity/'+tier].update(n=1,equal=int(d==0),later_better=int(d>0),now_better=int(d<0),now_only=int(vn==1 and vw<=0),wait_only=int(vw==1 and vn<=0),both=int(vn==vw==1),neither=int(max(vn,vw)<=0))
            if qa==2:
                dif=vw-vm
                S['wait_actual/'+tier].update(n=1,decline=int(wt is None),mask_decline=int(dt is None),changed_plan=int(wt!=dt),gain=int(dif>0),loss=int(dif<0),net=dif,
                   now_only=int(vn==1 and vw<=0),correct_wait=int(vw>vn),worse_wait=int(vw<vn),same_time_value=int(vw==vn))
            for arm in AR:
                pr=finals[arm][j];pw=float(pr[DF>0].sum());pn=float(pr[DF<0].sum());p0=float(pr[DF==0].sum());s=S['cal/'+tier+'/'+arm]
                s.update(n=1,nll=-float(np.log(max(pr[vn+1,vw+1],1e-12))),brier=(float(d>0)-pw)**2,brier_same=(float(d==0)-p0)**2,
                    forecast_later_gain=pw,forecast_now_gain=pn,predicted=float((pr*DF).sum()),actual=d)
            if raw:
                able=[max([0]+[value(z,out[r][key]['z'],g0) for key in raw if key[0]==t]) for t in range(2)]
                best=max(able);frozen_best=max(0,vn,vw);current=report['A'+str(LAST)]['net']
                S['oracle/'+tier].update(n=1,all=best,frozen=frozen_best,doing=current,missing_proposal=best-frozen_best,choice=frozen_best-current,
                    lost_by_wait=int(able==[1,0]),possible_only_later=int(able==[0,1]),
                    chose_wait_but_lost=int(qa==2 and able==[1,0]),always_b=int(best==0))
            for label,yes in [('live_wait_wins',qa==2 and d>0 and vw>vm),('late_loses_real_opportunity',qa==2 and vn>vw and vn>0),
                              ('selected_now_correct',qa==1 and vn>vw and vn>0),('new_signal_hurt',qa==2 and vw<vm)]:
                key=tier+'/'+label
                if yes and key not in examples:
                    examples[key]=dict(root=int(r),target=g0,z=z,op=op[j],arrived=arr[j],mode=qa,
                        routes={a:[choose[a],out[r][choose[a]]['z'],report[a]['net']] for a in ('N','W','D','B')})
    assert ballot==keep['values'] and {a:max(('K','B',a),key=ballot.get) for a in AR}==keep['keep']==end['keep']
    assert all(bill[a]==end['bill'][a] for a in AR)
    assert sum((x for k,x in S.items() if k.startswith('physical/')),Counter())==end['cost']
    return dict(i=i,world=origin['world'],keep=keep['keep'],ballot=ballot,fixed=max(fixed,key=fixed.get),fixed_ballot=fixed,bill=bill,cost=end['cost'],stats=S,examples=examples)

def main():
    native=rd(R/'exit.json');assert native['complete'] and all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in rd(R/'start.json')['pins'].items())
    with ProcessPoolExecutor(max_workers=C['workers']) as ex:rows=list(ex.map(analyze,C['sources']))
    S=defaultdict(Counter);bill=defaultdict(Counter)
    for row in rows:
        for k,s in row['stats'].items():S[k].update(s)
        for a,b in row['bill'].items():bill[a].update(b)
    assert sum((Counter(r['cost']) for r in rows),Counter())==native['cost']
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);col=('n','sent','now','wait','declined','physical','rescue','strict','harm','net','both','timely','intact')
        w.writerow(['tier','policy',*col])
        for part in ('near','tight','combined'):
            for a in ['B','K','E','N','W','D','J','M','A_masked','A_kept','U_kept',*[a+str(t) for t in C['stages'] for a in AR]]:
                q=Counter()
                for tier in ('near','tight') if part=='combined' else (part,):q.update(S['held/'+tier+'/'+a])
                w.writerow([part,a,*[q[c] for c in col]])
    save(E/'results.json',dict(native=native,bill=bill,pooled=S,sources=rows));print('verified from stored paths',native['cost'],'recomputed',dict(S['audit']),flush=True)
if __name__=='__main__':main()
