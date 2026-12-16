"""No new environment work: audit paid evidence, infer before/after scope, score on real disjoint outcomes."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv,hashlib,sys
E=Path(__file__).resolve().parent;ROOT=E.parents[2];R=E/'run1';OLD=E.parent/'transfer_feedback_learner_v346';K0=E.parent/'future_practice_value_v345';V344=E.parent/'response_guided_retry_v344';V343=E.parent/'owner_referral_v343'
sys.path.insert(0,str(K0))
from analyze345 import audit_path,rd,save,stream,data,close,school,tally,soft,matrix,prior_decision,response,netscores
import numpy as np
C=rd(E/'contract.json');A='AFU';END=C['stages'][-1];BLOCK=C['block']
ys=np.array([[i for i in range(4) if i!=z] for z in range(4)])
I=np.eye(4)[ys]
TAB=np.array([[[(-1 if z&~y else int(bool(g&y&~z))) for g in (1,2)] for y in range(4)] for z in range(4)])
def dec(c):return None if c==0 else (int(c)-1)//2
def target(c):return 0 if c==0 else 1<<((int(c)-1)%2)
def want(z,y):return [g for g in (1,2) if not z&g and TAB[z,y,g-1]!=1]
def logp(a):return np.log(np.maximum(a,1e-12))
def probability(z,p,d):
    return (p[:,None]*d)@I[z]+(1-p)[:,None]*np.eye(4)[z]
def update(w,e):
    p=np.clip(w,1e-15,1-1e-15)
    h=np.log(p/(1-p))+e
    out=np.exp(-np.abs(h));return np.where(h>=0,1/(1+out),out/(1+out))
def evid(r,d,z,y):
    if y==z:return np.array([logp(1-r[1])-logp(1-r[0]),0.])
    j=int(np.flatnonzero(ys[z]==y)[0]);return np.array([logp(r[1])-logp(r[0]),logp(d[1,j])-logp(d[0,j])])
def nn(w,x):
    h=x
    for i in (0,2):h=np.tanh(h@w[f'{i}.weight'].T+w[f'{i}.bias'])
    return h@w['4.weight'].T+w['4.bias'],h
def predictions(x,k,w,pre):
    h,_=nn(pre,x);s,_=nn(w,x);g=h[:,4:].reshape(-1,4,4,4);d0=np.take_along_axis(g,ys[None,None,:,:],axis=-1)
    d=soft(s[:,20:].reshape(-1,4,4,3)+d0)
    r=s[:,4:20].reshape(-1,4,4)+np.logaddexp.reduce(d0,-1)-g.diagonal(axis1=-2,axis2=-1)
    co=w['counts'][k];tot=co.sum(-1);others=np.take_along_axis(co,ys[None,None,:,:],axis=-1);p0=others.sum(-1)/tot
    return soft(h[:,:4]+s[:,:4]),np.stack((p0,1./(1+np.exp(-r))),-1),np.stack((others/others.sum(-1,keepdims=True),d),-2)
def policy(t,w,k,mode='mix'):
    z,r,d=t
    if mode=='mix':
        q=w[k];p=r[...,0]*(1-q[...,0])+r[...,1]*q[...,0];dr=d[...,0,:]*(1-q[...,1,None])+d[...,1,:]*q[...,1,None]
    else:
        j=int(mode=='local');p=r[...,j];dr=d[...,j,:]
    cond=p[...,None]*np.einsum('nbzm,zmy->nbzy',dr,I)+(1-p[...,None])*np.eye(4)
    u=np.einsum('nz,nbzy,zyg->nbg',z,cond,TAB).reshape(len(k),8)
    u=np.column_stack((np.zeros(len(k)),u));u[np.arange(len(k)),1+2*k]=-np.inf;u[np.arange(len(k)),2+2*k]=-np.inf
    return u

def groups(k,b1,z,y1,rr,rng):
    d=defaultdict(list)
    for i,v in enumerate(rr):
        if want(z[i],y1[i]):d[int(k[i]),int(b1[i]),int(z[i])].append(i)
    for topic,jj in sorted(d.items()):
        rng.shuffle(jj)
        for j in range(0,len(jj),2):yield topic,jj[j:j+2]
def val_of_test(menu,js,z,r,d,q,gs):
    """Compute expected decision gain by enumerating rare directional labels and doing Bayes explicitly."""
    n=len(js);p=r@(np.array([1-q[0],q[0]]));wp=np.array([1-q[1],q[1]])
    dbar=d[:,0,:]*(1-q[1])+d[:,1,:]*q[1];pred=[]
    means=[d[u]@TAB[z,ys[z]][:,[g-1 for g in gs[u]]] for u in range(n)]
    for i in range(n):
        evsi=0.
        for j,(pp,mu) in enumerate(zip(p,means)):
            before=max(0.,float((wp@mu).max()));after=0.
            for y in range(3):
                post=wp*d[i,:,y]/dbar[i,y]
                after+=dbar[i,y]*max(0.,float((post@mu).max()))
            evsi+=p[i]*pp*(after-before)/n
        jens=p[i]*sum(float(wp[h]*np.sum(d[i,h]*(logp(d[i,h])-logp(dbar[i])))) for h in range(2))
        pred.append((evsi,jens))
    return pred

def analyze(i):
    prefix=f'{i}_';raw=defaultdict(dict);S=defaultdict(Counter);public={};role={};batches=[];openings={};batch=None;ret=None;end=None;origin=None;probes_done=False
    for q in stream(R/f'{i}.jsonl.gz'):
        e=q['ev'];r=q.get('r')
        if e=='origin':origin=q
        elif e=='batch_start':
            assert not batch or (batch['sealed'] and (batch['ph']!='practice' or len(batch['updates'])==3))
            batch=dict(ph=q['ph'],ids=q['ids'],b1=dict(zip(q['ids'],q['first'])),level=q['level'],fore={},ticks=[],updates={},sealed=False,purchased=set());batches.append(batch)
            assert not any(r0 in raw for r0 in q['ids'])
        elif e=='first_forecast':
            assert batch['ph']=='practice' and not batch['sealed'] and set(raw[r])=={None} and r in batch['b1'];batch['fore'][r]=q
        elif e=='tickets':
            assert not batch['sealed'] and all(set(raw[r0])=={None,b} for r0,b in batch['b1'].items() if r0 in {r1 for r1,b1 in q['menu']})
            batch['ticks'].append(q);batch['purchased'].update(tuple(q['menu'][j]) for j in set(q['pick'].values()))
        elif e=='batch_sealed':
            assert q['ids']==batch['ids'] and q['groups']==len(batch['ticks']);batch['sealed']=True;batch['eligible']=q['eligible']
        elif e=='updated':
            assert batch['sealed'] and batch['ph']=='practice';batch['updates'][q['arm']]=q
        elif e=='opening_sealed':
            assert not any(r0 in raw for r0 in q['ids']) and (not q['ph'].startswith('held') or ret is not None)
            openings[q['ph']]=q
        elif e=='keep':
            assert all('whole_'+s in openings for s in ('near','tight')) and not ret;ret=q
        elif e=='probe_done':probes_done=True
        elif e=='end':end=q
        elif e=='path':
            audit_path(q);b=q['rc']['b'];ph=q['phase'];tr=q['tr'];p=(q['rc']['x'],q['rc']['k'])
            if r in role:assert role[r]==ph and public[r]==p
            assert b not in raw[r];role[r]=ph;public[r]=p
            if ph=='practice' or ph.startswith('probe'):
                assert batch['ph']==ph and r in batch['b1']
                if b is not None:
                    if b==batch['b1'][r]:
                        assert not batch['sealed'] and None in raw[r] and (r in batch['fore'] or ph!='practice')
                    else:assert batch['sealed'] and (ph!='practice' or (r,b) in batch['purchased'])
            if ph.startswith(('held','whole')):assert ph in openings
            if ph.startswith('judge'):assert probes_done
            raw[r][b]=(q['z'],len(tr),tuple(s[2] for s in tr),response(tr) if ph in ('practice','probe_near','probe_tight') and len(raw[r])<2 else None)
            S['physical/'+ph].update(episodes=1,steps=len(tr))
    assert origin and end and ret and probes_done
    books={k:data(R/(prefix+k+'.npz')) for k in C['banks']};allpublic={}
    for ph,base in books.items():
        rr=base['rr'];assert len(rr)==3*C['banks'][ph][1]
        for j,r in enumerate(rr):
            p,k=public[r];xx=np.r_[np.tanh(np.asarray(p[1:8],dtype='f')/4),np.eye(4,dtype='f')[k]]
            close(xx,base['X'][j]);assert k==base['k'][j] and role[r]==ph and r not in allpublic
            allpublic[r]=(base,j)
    assert len(raw)==len(allpublic)
    before=data(V344/'run1'/f'{i}_common.npz')
    states={t:{a:data(R/(prefix+f'{a}_{t}.npz')) for a in A} for t in C['stages']}
    counts={a:np.full_like(states[0][a]['counts'],C['topic_prior']) for a in A};weights={a:np.full_like(states[0][a]['w'],.5) for a in A}
    bills={a:Counter() for a in A};expr=[]
    def pay(a,r,b):bills[a].update(episodes=1,steps=raw[r][b][1])
    for r in books['memory']['rr']:
        assert len(raw[r])==4;k=public[r][1];z=raw[r][None][0]
        for b,(y,n,_,_) in raw[r].items():
            for a in A:
                pay(a,r,b)
                if b is not None:counts[a][k,b,z,y]+=1
    for a in A:close(counts[a],states[0][a]['counts']);close(weights[a],states[0][a]['w'])
    rng=[np.random.default_rng((C['seed']+i)*73+j) for j in (5,6)]
    preitems=[]
    snapA=states[END]['A'];pb={}
    for block in batches:
        ph=block['ph'];tr=ph=='practice';rr=block['ids'];n=len(rr);lab='near' if (len(ph)>8 and ph.endswith('_near')) or (tr and block['level']<=C['ordinary_roots']) else 'tight';g=rng[0 if tr else 1]
        bk,firstix=allpublic[rr[0]];sl=slice(firstix,firstix+n);X=bk['X'][sl];k=bk['k'][sl];assert rr==bk['rr'][sl].tolist()
        b1=list(block['b1'].values());zs=[raw[r][None][0] for r in rr];y1=[raw[r][b1[j]][0] for j,r in enumerate(rr)]
        old,_=prior_decision(V343/'run1'/f'{i}_D_final.npz',X,k);assert np.array_equal(old['b'],b1)
        gs=[want(z,y) for z,y in zip(zs,y1)]
        eligible=[j for j,v in enumerate(gs) if v];assert len(eligible)==block['eligible']
        ans={};ss=[]
        for j in eligible:
            z=zs[j];y=y1[j];r=rr[j];b=b1[j]
            xx=np.r_[X[j],np.eye(4,dtype='f')[[b,z,y]].reshape(-1)]
            ff=np.column_stack((raw[r][None][3],raw[r][b][3]));ss.append((xx,ff))
        if ss:
            p=netscores(i,'F',np.stack([a for a,b in ss]),np.stack([b for a,b in ss]))[1];ans=dict(zip(eligible,p))
        S['audit'].update(receipt_forecasts=len(ans))
        training={a:{} for a in A}
        if tr:
            for a in A:weights[a]=(1-C['refresh'])*weights[a]+C['refresh']/2
            for j,r in enumerate(rr):
                q=block['fore'][r];assert q['z']==zs[j]
                for a in A:
                    pay(a,r,None);pay(a,r,b1[j]);training[a][r,b1[j]]=(*q['forecast'][a],1.)
        else:
            Bk=pb[ph]=dict(bk=bk,table=predictions(X,k,snapA,before),groups=[],eligible=eligible)
        gg=list(groups(k,b1,zs,y1,rr,g));assert len(gg)==len(block['ticks'])
        for (topic,js),t in zip(gg,block['ticks']):
            kk,first,z=topic;alts=[b for b in range(4) if b not in (kk,first)];opts=[(rr[j],b) for j in js for b in alts];assert t['menu']==[list(x) for x in opts] and t['topic']==[kk,first,z] and t['j']==js
            q=dict(zip(opts,t['forecasts']['A']));w=weights['A'] if tr else snapA['w'];means={}
            for b in alts:
                hh=np.array([q[rr[j],b][0] for j in js]);dd=np.array([q[rr[j],b][1] for j in js])
                vv=val_of_test(opts,js,z,hh,dd,w[kk,b,z],[gs[j] for j in js])
                for j,v in zip(js,vv):means[rr[j],b]=v
            close([means[x] for x in opts],t['info'])
            order=g.permutation(len(opts)).tolist();blind=bool(g.random()<C['blind']);nu=int(g.integers(len(opts)))
            assert order==t['perm'] and blind==t['blind'] and nu==t['fav']['U']
            da,db=t['info'][t['fav']['A']];assert t['fav']['A']==max(order,key=lambda j:t['info'][j]);assert t['fav']['F']==max(order,key=lambda j:t['immediate'][j])
            for qj,(r,b) in enumerate(opts):
                j=js[qj//2];hh=[(sum(ans[j][b,y] for y in range(4) if TAB[z,y,x-1]>0),-x) for x in gs[j]];p,mg=max(hh)
                close(p,t['immediate'][qj]);assert t['goals'][qj]==-mg
                if not tr:
                    u0,d0=Bk['table'][1:];r0,d1=t['forecasts']['A'][qj];close(u0[j,b,z],r0);close(d0[j,b,z],d1)
            for a in A:
                n0=t['pick'][a];assert n0==(nu if blind else t['fav'][a]);r,b=opts[n0]
                p=1/len(opts);inclusion=p if a=='U' else C['blind']*p+(1-C['blind'])*(n0==t['fav'][a]);assert t['weights'][a]==p/inclusion
                if tr:
                    training[a][r,b]=(*t['forecasts'][a][n0],t['weights'][a]);pay(a,r,b)
                    S['practice/bought/'+a].update(tally(z,raw[r][b][0],t['goals'][n0]))
            if tr:
                S['practice/tickets'].update(n=1,near=lab=='near',two=len(js)==2,EVSI=da>0,favored_not_uniform=t['fav']['A']!=nu,
                    actual_not_U=t['pick']['A']!=nu,other_root=opts[t['pick']['A']][0]!=opts[nu][0])
            else:Bk['groups'].append(t)
        S['audit'].update(menus=len(gg))
        if tr:
            S['practice/coverage'].update(n=n,eligible=len(eligible))
            for a,obs in training.items():
                delta=np.zeros_like(weights[a]);freq=direct=0
                for (r,b),(rprob,d,w0) in obs.items():
                    k0=public[r][1];z=raw[r][None][0];y=raw[r][b][0];rho=np.array(rprob);dirs=np.array(d);strength=evid(rho,dirs,z,y)
                    delta[k0,b,z]+=w0*strength;counts[a][k0,b,z,y]+=w0;freq+=1;direct+=z!=y
                    S['prequential/'+lab+'/'+a].update(n=1,direct=z!=y,freq_ll=float(strength[0]),dir_ll=float(strength[1]))
                ref=weights[a];new=update(ref,delta);weights[a]=new
                t0=block['updates'][a];assert (t0['freq'],t0['direction'])==(freq,direct)
                close(counts[a],t0['counts']);close(new,t0['w']);S['audit'].update(verified_feedback=freq,direction_rows=direct)
                mask=delta[...,1]!=0
                S['feedback/'+lab+'/'+a].update(weaker=int((mask&(new[...,1]<ref[...,1])).sum()),stronger=int((mask&(new[...,1]>ref[...,1])).sum()),turned_to_pool=int((mask&(ref[...,1]>.5)&(new[...,1]<.5)).sum()),turned_to_local=int((mask&(ref[...,1]<.5)&(new[...,1]>.5)).sum()))
                if block['level'] in C['stages']:close(states[block['level']][a]['counts'],counts[a]);close(states[block['level']][a]['w'],new)
        elif not tr:
            for j,r in enumerate(rr):assert len(raw[r])==4
    # Recompute the actual opening decisions and whole adoption, then score fresh paths.
    points={a:0 for a in ('K','B',*A)}
    for ph,entry in openings.items():
        b=books[ph];rids=b['rr'];k=b['k'];p=entry['plans'];held=ph.startswith('held');tier=ph.rsplit('_',1)[1]
        assert rids.tolist()==entry['ids']
        for n in C['stages'] if held else (END,):
            for a in A:
                w=states[n][a];out=policy(predictions(b['X'],k,w,before),w['w'],k).argmax(1);assert np.array_equal(out,p[a+str(n)])
                S['audit'].update(opening_decisions=len(k))
        if held:
            tab=predictions(b['X'],k,snapA,before)
            for m in ('pool','local'):assert np.array_equal(policy(tab,snapA['w'],k,m).argmax(1),p['A_'+m])
        K=np.zeros(len(k),int)
        if origin['K']=='L':
            basis=data(OLD/'run1'/f'{i}_basis.npz');st=data(OLD/'run1'/f'{i}_student_2304.npz')
            h,hh=nn(before,b['X']);f=np.column_stack((np.ones(len(k)),(np.column_stack((b['X'],hh))-basis['mean'])@basis['proj']))
            zz=soft(h[:,:4]);yy=soft(h[:,4:].reshape(-1,4,4,4))
            q=np.einsum('nz,nbzy,zyg->nbg',zz,yy,TAB)
            K=matrix(q,f,st['L_beta'],k).argmax(1)
        elif origin['K']=='K':
            if origin['older']=='F':
                w=V344/'run1'/f'{i}_F_opening.npz';cf=V344/'run1'/f'{i}_F_verify.npz'
            elif origin['older']=='K' and rd(V343/'run1'/f'{i}.json')['kept']['D']:
                w=V343/'run1'/f'{i}_D_final.npz';cf=V343/'run1'/f'{i}_D_verify.npz'
            else:w=None
            if w:
                v,_=prior_decision(w,b['X'],k,cal=cf);K=np.where(v['q'][:,0]>v['q'][:,1],1+2*v['b']+(v['g']==2),0)
        assert np.array_equal(K,p['K']) and all(x==0 for x in p['B'])
        for j,r in enumerate(rids):
            z=raw[r][None][0];codes={a:v[j] for a,v in p.items()}
            if held:
                for a,ch in ret['kept'].items():codes[a+'_kept']=codes[a+str(END) if a==ch else ch]
            t={}
            for a,c in codes.items():
                b0=dec(c);y=raw[r][b0][0];g=target(c)
                s=tally(z,y,g);t[a]=s;S[('held/' if held else 'whole/')+tier+'/'+a].update(s)
            if held:
                for aa,bb in [('A_kept','U_kept'),('A_kept','F_kept'),('A_kept','K'),('A'+str(END),'A_pool'),('A'+str(END),'A_local')]:
                    d=t[aa]['net']-t[bb]['net'];p1=raw[r][dec(codes[aa])][2];p2=raw[r][dec(codes[bb])][2]
                    S['held/paired/'+tier+'/'+aa+'-'+bb].update(n=1,action=p1!=p2,better=d>0,worse=d<0,same=d==0,net=d,dual=t[aa]['both']-t[bb]['both'])
            else:
                for a in points:points[a]+=t[a+str(END) if a in A else a]['net']
                for a in A:
                    for code in (0,codes['K'],codes[a+str(END)]):pay(a,r,dec(code))
    assert points==ret['points'] and {a:max(('K','B',a),key=points.get) for a in A}==ret['kept']==end['keep']
    assert all(bills[a]==end['bill'][a] for a in A)
    # Compare SAME topic weight updates made from one actually observed label, not permanent probe training.
    benches={}
    for ti in ('near','tight'):
        j=books['judge_'+ti];k=j['k'];tr=predictions(j['X'],k,snapA,before);menu=policy(tr,snapA['w'],k);b0=menu.argmax(1);n=len(k)
        z,y,u,h=school(j,raw);ph=np.zeros((n,9),int);ym=np.zeros((n,9),int)
        for l,rr in enumerate(j['rr']):
            seq={}
            for c in range(9):
                br=dec(c);v=raw[rr][None if br==k[l] else br];p=v[2]
                ph[l,c]=seq.setdefault(p,len(seq));ym[l,c]=v[0]
        benches[ti]=dict(bk=j,tr=tr,base=b0,menu=menu,utilities=u,harms=h,routes=ph,ends=ym)
    examples={};pairrows=[]
    for name,b in pb.items():
        tier=name.rsplit('_',1)[1];rr=b['bk']['rr'];k=b['bk']['k'];tr=b['table'];w0=snapA['w']
        lookup={r:j for j,r in enumerate(rr)}
        for t in b['groups']:
            kk,first,z=t['topic'];opts=[tuple(v) for v in t['menu']];vv={}
            for a0,(r,b0) in enumerate(opts):
                j=lookup[r];y=raw[r][b0][0];r0,d=tr[1][j,b0,z],tr[2][j,b0,z];old=w0[kk,b0,z];dw=update(old,evid(r0,d,z,y))
                P0=int(TAB[z,y,t['goals'][a0]-1])
                w0e=old[0];w0d=old[1];ch=z!=y 
                # Separate calibration of WHETHER something changes from WHICH outcome follows.
                sc=S['probe/prediction/'+tier];sc.update(n=1,changed=ch)
                for a,wr,wd in [('pool',0.,0.),('local',1.,1.),('mix',w0e,w0d)]:
                    rh=r0[0]*(1-wr)+r0[1]*wr;di=d[0]*(1-wd)+d[1]*wd
                    sc[a+'_freq']-=float(logp(rh if ch else 1-rh))
                    if ch:sc[a+'_dir']-=float(logp(di[int(np.flatnonzero(ys[z]==y)[0])]))
                out={}
                for depth,bench in benches.items():
                    jj=np.flatnonzero(bench['bk']['k']==kk);mt=bench['menu'][jj].copy();rc=bench['base'][jj];tr0=bench['tr'];r_=tr0[1][jj,b0,z];d_=tr0[2][jj,b0,z]
                    v0=probability(z,r_@np.array([1-old[0],old[0]]),d_[:,0]*(1-old[1])+d_[:,1]*old[1])
                    v1=probability(z,r_@np.array([1-dw[0],dw[0]]),d_[:,0]*(1-dw[1])+d_[:,1]*dw[1])
                    j0=1+2*b0
                    mt[:,j0:j0+2]+=tr0[0][jj,z,None]*((v1-v0)@TAB[z]);nc=mt.argmax(1);un=bench['utilities'][jj,nc]-bench['utilities'][jj,rc]
                    harm=bench['harms'][jj,nc]-bench['harms'][jj,rc];real=bench['routes'][jj,nc]!=bench['routes'][jj,rc]
                    end0=bench['ends'][jj,rc];end1=bench['ends'][jj,nc]
                    out[depth]=dict(net=int(un.sum()),rescue=int((un+harm).sum()),harm=int(harm.sum()),dif=int((nc!=rc).sum()),actual=int(real.sum()),actual_net=int(un[real].sum()),dual=int(((end1==3).astype(int)-(end0==3)).sum()))
                    if a0==t['pick']['A']:
                        for signal in (-1,1):
                            key='one_lesson_'+depth+'_'+str(signal)
                            cand=np.flatnonzero(real&(signal*un>0))
                            if key in examples or not len(cand):continue
                            l=int(cand[0]);wf=int(bench['bk']['rr'][jj[l]])
                            examples[key]=dict(practice=int(r),z=z,y=y,b=b0,current_utility=int(P0),w_before=old.tolist(),w_after=dw.tolist(),
                                witness=wf,witness_z=int(raw[wf][None][0]),plan_before=int(rc[l]),plan_after=int(nc[l]),
                                old_y=int(end0[l]),new_y=int(end1[l]),delta=int(un[l]))
                vv[(r,b0)]=(out,P0)
            if len(opts)==4:
                r,s=opts[0][0],opts[2][0];j,l=lookup[r],lookup[s]
                for _,b0 in opts[:2]:
                    y0,y1_=raw[r][b0][0],raw[s][b0][0]
                    for goal in (1,2):
                        sign0,sig1=TAB[z,y0,goal-1],TAB[z,y1_,goal-1]
                        local=[float((tr[2][t0,b0,z,1]@TAB[z,ys[z],goal-1])) for t0 in (j,l)]
                        opposite=sign0*sig1<0;pred=local[0]*local[1]<0;right=pred and opposite and local[0]*sign0>0
                        S['probe/scope/'+tier].update(n=1,opposite=int(opposite),forecast_opposite=int(pred),correct_both=int(right))
                        key='scope_matched_'+tier if right else 'scope_conflict_'+tier
                        if opposite and key not in examples:
                            examples[key]=dict(roots=[r,s],x=[public[r][0],public[s][0]],topic=t['topic'],move=b0,goal=goal,y=[y0,y1_],local=local,consistent=right)
            nums={}
            for a,ix in t['pick'].items():
                entry,end0=vv[opts[ix]];nums[a]=sum(x['net'] for x in entry.values())
                for depth,d in entry.items():
                    S['probe/effect/'+tier+'/'+depth+'/'+a].update(n=1,plus=d['net']>0,minus=d['net']<0,zero=d['net']==0,**d)
                S['probe/overall/'+a].update(n=1,net=nums[a],good=nums[a]>0,bad=nums[a]<0,same=nums[a]==0,actual_net=sum(x['actual_net'] for x in entry.values()),current_harm=end0<0,current_help=end0>0)
                pv,_=vv[opts[t['fav'][a]]];S['probe/preferred/'+a].update(n=1,net=sum(v0['net'] for v0 in pv.values()))
            quality=[sum(t0['net'] for t0 in x.values()) for x,p0 in vv.values()]
            S['probe/opportunity'].update(n=1,different=max(quality)!=min(quality),possible=max(quality)>0,best=max(quality))
            for a in 'FU':
                d=nums['A']-nums[a];S['probe/paired/A-'+a].update(n=1,better=d>0,worse=d<0,tie=d==0,net=d,different=t['pick']['A']!=t['pick'][a])
            pairrows.append([tier,int(opts[0][0]),len(opts),*[t['pick'][a] for a in A],*[nums[a] for a in A],max(quality)])
    assert sum((s for n,s in S.items() if n.startswith('physical/')),Counter())==end['cost']
    return dict(i=i,world=end['world'],keep=end['keep'],cost=end['cost'],bill=bills,stats=S,examples=examples,pairs=pairrows)
def main():
    exit=rd(R/'exit.json');assert exit['complete'] and all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in rd(R/'start.json')['pins'].items())
    with ProcessPoolExecutor(max_workers=C['workers']) as p:ss=list(p.map(analyze,C['sources']))
    total=defaultdict(Counter);bill=defaultdict(Counter)
    with (E/'probe_pairs.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['source','tier','first_root','choice_n','A_choice','F_choice','U_choice','A_delta','F_delta','U_delta','hindsight_best'])
        for a in ss:
            for t in a.pop('pairs'):w.writerow([a['i'],*t])
            for p,b in a['bill'].items():bill[p].update(b)
            for k,n in a['stats'].items():total[k].update(n)
    assert sum((Counter(a['cost']) for a in ss),Counter())==exit['cost']
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);cols=('n','sent','rescue','harm','net','both','timely','intact');w.writerow(['tier','stage','arm',*cols])
        for t in ('near','tight','combined'):
            for n,menu in [(m,[(a,a+str(m)) for a in A]) for m in C['stages']]+[('retained',[(a,a+'_kept') for a in A]+[(a,a) for a in ('B','K','A_pool','A_local')])]:
                for a,key in menu:
                    v=Counter()
                    for d in ('near','tight') if t=='combined' else (t,):v.update(total['held/'+d+'/'+key])
                    w.writerow([t,n,a,*[v[x] for x in cols]])
    save(E/'results.json',dict(native=exit,bill=bill,pooled=total,sources=ss));print('paid evidence verified',exit['cost'],'audit',dict(total['audit']),flush=True)
if __name__=='__main__':main()
