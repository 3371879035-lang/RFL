"""Stored-only evaluation. Marginal transfer is scored on physical outcomes from DIFFERENT task IDs."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
for kk in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[kk]='1'
import gzip,json,csv,sys,hashlib
import numpy as np
E=Path(__file__).resolve().parent;R=E/'run1';ROOT=E.parents[2];P=E.parent/'response_guided_retry_v344';V343=E.parent/'owner_referral_v343'
sys.path.insert(0,str(P));from analysis344 import audit_path,response,netscores,soft,opening as prior_decision
def rd(p):return json.loads(p.read_bytes())
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.item())
cfg=rd(E/'contract.json');AR='ACFU';final=str(cfg['stages'][-1])
def data(p):
    with np.load(p) as z:return dict(z.items())
def stream(p):
    with gzip.open(p,'rt',encoding='utf8') as f:
        for ln in f:yield json.loads(ln)
def action(c):return None if c==0 else (int(c)-1)//2
def goal(c):return 0 if c==0 else 1<<((int(c)-1)%2)
def reward(z,y,g):return -1 if int(z)&~int(y) else int(bool(g&int(y)&~int(z)))
table=np.array([[[reward(z,y,g) for g in (1,2)] for y in range(4)] for z in range(4)])
def eligible(z,y):return [g for g in (1,2) if not g&z and reward(z,y,g)!=1]
def tally(z,y,g):return dict(n=1,sent=int(bool(g)),rescue=int(reward(z,y,g)==1),harm=int(bool(int(z)&~int(y))),net=reward(z,y,g),both=int(y==3),timely=int(bool(y&1)),intact=int(bool(y&2)))
def matrix(q,phi,be,k):
    x=q+np.einsum('nd,bdg->nbg',phi,be);v=np.column_stack((np.zeros(len(k)),x.reshape(len(k),8)))
    v[np.arange(len(v)),1+2*k]=-np.inf;v[np.arange(len(v)),2+2*k]=-np.inf
    return v
def up(P,be,f,q,b,z,y,w):
    v=P[b]@f;c=w/(1+w*f@v);be[b]+=c*v[:,None]*(table[z,y]-q[b]-f@be[b]);P[b]-=c*np.outer(v,v)
def school(bank,outs):
    rr=bank['rr'];k=bank['k'];z=np.array([outs[r][None][0] for r in rr]);ys=np.array([[outs[r][None if kk==b else b][0] for b in range(4)] for r,kk in zip(rr,k)])
    u=np.zeros((len(rr),9),dtype=int);harm=u.copy()
    for b in range(4):
        u[:,1+2*b:3+2*b]=table[z,ys[:,b]];harm[:,1+2*b:3+2*b]=((z&~ys[:,b])!=0)[:,None]
    return z,ys,u,harm
def close(x,y):np.testing.assert_allclose(x,y,rtol=1e-6,atol=6e-6)
def analysis(i):
    pre={};ask={};probe={};skips=set();orders={};phs={};public={};out=defaultdict(dict);bills={a:Counter() for a in AR};cnt=defaultdict(Counter);ex={};sight={};pylog=[]
    origin=None;kept=None;rec_end=None;current_probe=None
    for l in stream(R/f'{i}.jsonl.gz'):
        ev=l['ev'];r=l.get('r')
        if ev=='origin':origin=l
        elif ev=='pre':assert r not in out;pre[r]=l
        elif ev=='ask':
            assert set(out[r])=={None,pre[r]['b1']};ask[r]=l
            if l['elig']:pylog.append((r,pre[r]['b1'],l))
        elif ev=='probe_skip':
            assert set(out[r])=={None,l['b1']};skips.add(r)
        elif ev=='probe_ask':
            assert set(out[r])=={None,l['b1']};probe[r]=l;pylog.append((r,l['b1'],l))
        elif ev=='sealed':
            if l['ph']=='held':assert kept is not None
            assert not any(r0 in out for r0 in l['rr']);orders[l['ph']]=l
        elif ev=='keep':assert 'whole' in orders and 'held' not in orders;kept=l
        elif ev=='end':rec_end=l
        elif ev=='path':
            audit_path(l);ph=l['phase'];b=l['rc']['b'];tr=l['tr'];raw=(l['rc']['x'],l['rc']['k'])
            if r not in public:public[r]=raw;phs[r]=ph
            assert raw==public[r] and ph==phs[r] and b not in out[r]
            if ph=='practice':
                assert r in pre
                if b not in (None,pre[r]['b1']):assert r in ask and b in ask[r]['b'].values()
            if ph in ('whole','held'):assert ph in orders
            if ph=='probe' and len(out[r])>=2:assert r in probe
            if ph in ('practice','probe') and len(out[r])<2:sight[r,b]=response(tr)
            if ph=='witness':assert len(probe)+len(skips)==3*cfg['banks']['probe'][1]
            out[r][b]=l['z'],len(tr)
            cnt['physical/'+ph].update(episodes=1,steps=len(tr))
    assert rec_end and rd(R/f'{i}.json')['kept']==kept['kept']
    b0=data(R/f'{i}_basis.npz');weights=data(P/'run1'/f'{i}_common.npz');B={}
    for ph,(offset,per) in cfg['banks'].items():
        v=B[ph]=data(R/f'{i}_{ph}_public.npz');rr=v['rr'];xx=np.array([public[r][0][1:8] for r in rr],dtype='f');kk=np.array([public[r][1] for r in rr])
        assert len(rr)==3*per and all(phs[r]==ph for r in rr) and np.array_equal(kk,v['k'])
        X=np.column_stack((np.tanh(xx/4),np.eye(4,dtype='f')[kk]));close(X,v['X'])
        h=X
        for n in (0,2):h=np.tanh(h@weights[f'{n}.weight'].T+weights[f'{n}.bias'])
        H=np.column_stack((X,h)).astype(float);ft=np.column_stack((np.ones(len(rr)),(H-b0['mean'])@b0['proj']));close(ft,v['phi'])
        y=h@weights['4.weight'].T+weights['4.bias'];pz=soft(y[:,:4]);cond=soft(y[:,4:].reshape(-1,4,4,4));sq=np.einsum('nz,nbzy,zyg->nbg',pz,cond,table)
        close(sq,v['q'])
    assert len(out)==sum(len(v['rr']) for v in B.values())
    MEM=B['memory'];W=B['witness'];Z,Y,M,_=school(MEM,out);wz,wy,WU,WH=school(W,out)
    for bankname,zz,ys in [('memory',Z,Y),('witness',wz,wy)]:
        v=data(R/f'{i}_{bankname}_outcomes.npz');assert np.array_equal(zz,v['z']) and np.array_equal(ys,v['y'])
    for r in MEM['rr']:
        assert len(out[r])==4
        for a in AR:
            for _,n in out[r].values():bills[a].update(episodes=1,steps=n)
    lookup={int(r):(v['X'][j],int(v['k'][j])) for v in B.values() for j,r in enumerate(v['rr'])}
    aq=[];seq=[]
    for r,b1,l in pylog:
        x,k=lookup[r];z=l['z'];y=l['y1'];assert [z,y]==[out[r][None][0],out[r][b1][0]]
        aq.append(np.r_[x,np.eye(4,dtype='f')[[b1,z,y]].reshape(-1)])
        seq.append(np.column_stack((sight[r,None],sight[r,b1])))
    preds=[]
    for a0 in range(0,len(aq),192):preds.extend(netscores(i,'F',np.stack(aq[a0:a0+192]),np.stack(seq[a0:a0+192]))[1])
    close(np.stack(preds),np.array([l['py'] for r,b,l in pylog]));cnt['checks'].update(seeker_predictions=len(preds))
    def buy(a,r,b):bills[a].update(episodes=1,steps=out[r][b][1])
    D=MEM['phi'].shape[1];lam=cfg['ridge'];mats=np.array([lam*np.eye(D)+MEM['phi'][MEM['k']!=b].T@MEM['phi'][MEM['k']!=b] for b in range(4)])
    rhs=np.array([MEM['phi'][MEM['k']!=b].T@(table[Z,Y[:,b]]-MEM['q'][:,b])[MEM['k']!=b] for b in range(4)])
    gram={a:mats.copy() for a in AR};linear={a:rhs.copy() for a in AR};snap={}
    def ck(stage):
        vv=data(R/f'{i}_student_{stage}.npz');snap[stage]=vv
        for a in AR:
            close(np.linalg.inv(gram[a]),vv[a+'_P']);close(np.linalg.solve(gram[a],linear[a]),vv[a+'_beta'])
    ck(0);V=B['practice'];rng=np.random.default_rng((cfg['seed']+i)*71)
    for j,r in enumerate(V['rr']):
        h=pre[r];l=ask[r];b1=h['b1'];z,n0=out[r][None];y,n1=out[r][b1];gs=eligible(z,y);rr=sorted(set(range(4))-{b1,int(V['k'][j])})
        assert l['alt']==rr and l['elig']==bool(gs) and h['blind']==bool(rng.random()<.5) and h['uniform']==int(rng.choice(rr))
        assert set(out[r])=={None,b1,*l['b'].values()};xx=V['phi'][j];q=V['q'][j];outer=np.outer(xx,xx)
        cnt['practice/count'].update(roots=1,eligible=bool(gs),blind=h['blind'],extra=bool(l['b']),ineligible_ordinary=h['blind'] and not gs)
        if gs:
            py=np.array(l['py']);_,fb,fg=max((sum(py[b,y0] for y0 in range(4) if reward(z,y0,g)==1),-b,-g) for b in rr for g in gs);fb=-fb
            assert fb==l['fav']['F'] and l['fav']['U'] is None
            for a in 'AC':
                vs=l['score'][a];assert l['fav'][a]==(rr[int(vs[1]>vs[0])] if vs[0]!=vs[1] else fb)
                cnt['practice/preferences/'+a].update(n=1,differs_F=l['fav'][a]!=fb,tie=vs[0]==vs[1])
        for a in AR:
            buy(a,r,None);buy(a,r,b1);gram[a][b1]+=outer;linear[a][b1]+=xx[:,None]*(table[z,y]-q[b1])
            if not gs and not h['blind']:assert not l['b'];continue
            b=l['b'][a];w=l['w'][a];assert b==(h['uniform'] if (a=='U' or h['blind']) else l['fav'][a])
            assert w==(2. if not gs else 1. if a=='U' else .5/(.75 if l['fav'][a]==b else .25))
            yy=out[r][b][0];buy(a,r,b);gram[a][b]+=w*outer;linear[a][b]+=w*xx[:,None]*(table[z,yy]-q[b])
            if gs:
                _,gg=max((sum(py[b,y0] for y0 in range(4) if reward(z,y0,g)==1),-g) for g in gs)
                assert -gg==l['g'][a];cnt['practice/tried/'+a].update(tally(z,yy,-gg))
        if j+1 in cfg['stages']:ck(j+1)
    for ph in ('whole','held'):
        v=B[ph];plans=orders[ph]['plans'];rr=v['rr'];assert orders[ph]['rr']==rr.tolist()
        for stage in cfg['stages'] if ph=='held' else (int(final),):
            for a in AR:
                rc=matrix(v['q'],v['phi'],snap[stage][a+'_beta'],v['k']).argmax(1)
                assert np.array_equal(rc,plans[a+str(stage)]);cnt['checks'].update(opening_decisions=len(rr))
        live=rd(P/'run1'/f'{i}.json')['live']['F'];active=False
        if live=='F':wp=P/'run1'/f'{i}_F_opening.npz';vp=P/'run1'/f'{i}_F_verify.npz';active=True
        elif live=='K' and rd(V343/f'run1/{i}.json')['kept']['D']:wp=V343/f'run1/{i}_D_final.npz';vp=V343/f'run1/{i}_D_verify.npz';active=True
        if active:
            kp,_=prior_decision(wp,v['X'],v['k'],cal=vp);ka=np.where(kp['q'][:,0]>kp['q'][:,1],1+2*kp['b']+(kp['g']==2),0)
        else:ka=np.zeros(len(rr),dtype=int)
        assert np.array_equal(ka,plans['K'])
        for j,r in enumerate(rr):
            z=out[r][None][0];row={a:cc[j] for a,cc in plans.items()};row['B']=0
            if ph=='held':
                for a,n in kept['kept'].items():row[a+'_kept']=row[a+final if n==a else n]
            for a,cc in row.items():cnt[ph+'/'+a].update(tally(z,out[r][action(cc)][0],goal(cc)))
            if ph=='whole':
                for a in AR:
                    for targ in ('B','K',a+final):buy(a,r,action(row[targ]))
            else:
                for post in ('_kept',final):
                    for other in ('F','C','U','K'):
                        ab=row['A'+post];ref=row[other+(post if other!='K' else '')]
                        x1=tally(z,out[r][action(ab)][0],goal(ab));x0=tally(z,out[r][action(ref)][0],goal(ref))
                        d=x1['net']-x0['net']
                        cnt['direct/'+post+'/A-'+other].update(n=1,different=ab!=ref,better=d>0,worse=d<0,tie=d==0,delta=d,both=x1['both']-x0['both'])
    sc={a:cnt['whole/'+(a+final if a in AR else a)]['net'] for a in ['K','B',*AR]}
    assert sc==kept['score'] and {a:max(('K','B',a),key=sc.get) for a in AR}==kept['kept']
    assert all(bills[a]==rec_end['bill'][a] for a in AR)
    # Common-state paired probes: new baselines and FIRST result only at proposal; independent W after both commitments.
    Vp=B['probe'];MIX=np.arange(len(M));WIX=np.arange(len(WU));events=[]
    for j,r in enumerate(Vp['rr']):
        if r in skips:assert len(out[r])==2;continue
        l=probe[r];b1=l['b1'];z,y1=l['z'],l['y1'];rr=l['alt'];gs=eligible(z,y1);assert gs and set(rr)==set(range(4))-{b1,int(Vp['k'][j])}
        x=Vp['phi'][j];q=Vp['q'][j];py=np.array(l['py']);u_draw=int(rng.choice(rr))
        _,fb,fg=max((sum(py[b,y0] for y0 in range(4) if reward(z,y0,g)==1),-b,-g) for b in rr for g in gs);fb=-fb
        for nm,stage in [('early',0),('mature',int(final))]:
            vals=l['info'][nm];P0=snap[stage]['F_P'].copy();be=snap[stage]['F_beta'].copy();up(P0,be,x,q,b1,z,y1,1.)
            m0=matrix(MEM['q'],MEM['phi'],be,MEM['k']).argmax(1);w0=matrix(W['q'],W['phi'],be,W['k']).argmax(1);truth={};stored={};gains={};harms={};changed={};edges={}
            for b in rr:
                yy=out[r][b][0];v0=P0[b]@x;c=1/(1+x@v0);nums=[]
                for yi in range(4):
                    bnew=be.copy();bnew[b]+=c*v0[:,None]*(table[z,yi]-q[b]-x@be[b])
                    md=matrix(MEM['q'],MEM['phi'],bnew,MEM['k']).argmax(1)
                    d=(M[MIX,md]-M[MIX,m0]).sum();nums.append([int(d),int((md!=m0).sum())])
                    if yi==yy:
                        stored[b]=int(d);wd=matrix(W['q'],W['phi'],bnew,W['k']).argmax(1)
                        dW=WU[WIX,wd]-WU[WIX,w0];dh=WH[WIX,wd]-WH[WIX,w0]
                        truth[b]=int(dW.sum());harms[b]=int(dh.sum());gains[b]=truth[b]+harms[b];changed[b]=int((wd!=w0).sum());edges[b]=(wd,dW)
                expected=py[b]@np.array(nums);ii=rr.index(b);close(expected,[vals['V'][ii],vals['change'][ii]])
            assert vals['F']==fb and vals['U']==u_draw
            for a,idx in [('A','V'),('C','change')]:
                vs=vals[idx];assert vals[a]==(fb if vs[0]==vs[1] else rr[int(vs[1]>vs[0])])
            cx=cnt['probe/'+nm+'/opportunity'];cx.update(n=1,distinguishable=truth[rr[0]]!=truth[rr[1]],at_least_one_positive=max(truth.values())>0,best=max(truth.values()),worst=min(truth.values()))
            for a in AR:
                b=vals[a];p0=cnt['probe/'+nm+'/'+a];p0.update(n=1,W=len(WU),delta=truth[b],harm_delta=harms[b],rescue_delta=gains[b],switches=changed[b],positive=truth[b]>0,negative=truth[b]<0,zero=truth[b]==0,stored=stored[b],target_correct=truth[b]==max(truth.values()),predicted=vals['V'][rr.index(b)])
                g=-max((sum(py[b,y0] for y0 in range(4) if reward(z,y0,g)==1),-g) for g in gs)[1]
                now=reward(z,out[r][b][0],g)
                cnt['probe/'+nm+'/'+a+'/immediate_'+str(now)].update(n=1,positive=truth[b]>0,negative=truth[b]<0,delta=truth[b],switches=changed[b])
            a=vals['A'];d=truth[a]-truth[fb];v=cnt['probe/'+nm+'/paired_A-F'];v.update(n=1,diff=a!=fb,better=d>0,worse=d<0,equal=d==0,delta=d,memory_diff=stored[a]-stored[fb],predicted_diff=vals['V'][rr.index(a)]-vals['V'][rr.index(fb)],disagree_positive=int(a!=fb and truth[a]>0),disagree_negative=int(a!=fb and truth[a]<0))
            for other in ('C','U'):
                gb=vals[other];dd=truth[a]-truth[gb];cnt['probe/'+nm+'/paired_A-'+other].update(n=1,diff=a!=gb,better=dd>0,worse=dd<0,equal=dd==0,delta=dd)
            # Favor a diagnostic failure that taught a useful correction; report the first observed example of each sign, never train on it.
            for sign in ('help','hurt'):
                key=nm+'/'+sign;dwi=edges[a][1];xx=np.flatnonzero(dwi>0 if sign=='help' else dwi<0)
                if key not in ex and a!=fb and ((d>0 if sign=='help' else d<0)) and len(xx)>0:
                    ix=int(xx[0]);wid=int(W['rr'][ix]);fromc=int(w0[ix]);to=int(edges[a][0][ix]);yy0=out[r][a][0]
                    name_g=-max((sum(py[a,y0] for y0 in range(4) if reward(z,y0,g)==1),-g) for g in gs)[1]
                    ex[key]=dict(source=i,probe=int(r),witness=wid,B=z,first=b1,first_y=y1,A=a,A_y=yy0,F=fb,F_y=out[r][fb][0],new_target=name_g,A_future_net=truth[a],F_future_net=truth[fb],witness_before=fromc,witness_after=to,witness_B=int(wz[ix]),witness_before_result=out[wid][action(fromc)][0],witness_after_result=out[wid][action(to)][0])
            events.append([int(r),nm,a,fb,truth[a],truth[fb],stored[a],stored[fb],vals['V'][rr.index(a)],vals['V'][rr.index(fb)]])
    cost=sum((v for k,v in cnt.items() if k.startswith('physical/')),Counter());assert cost==rec_end['cost']
    return dict(i=i,world=rec_end['world'],kept=kept['kept'],ballot=sc,cost=cost,bill=bills,stats=cnt,examples=ex,detail=events)
def main():
    exitdata=rd(R/'exit.json');assert exitdata['complete'];pins=rd(R/'start.json')['pins']
    assert all(hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in pins.items())
    with ProcessPoolExecutor(max_workers=cfg['workers']) as p:src=list(p.map(analysis,cfg['sources']))
    pooled=defaultdict(Counter);b=defaultdict(Counter)
    with gzip.open(E/'probe_pairs.csv.gz','xt',encoding='utf8') as fp:
        w=csv.writer(fp);w.writerow(['source','probe','stage','A_trial','F_trial','future_A','future_F','historical_A','historical_F','forecast_A','forecast_F'])
        for s in src:
            for row in s.pop('detail'):w.writerow([s['i'],*row])
            for k,v in s['stats'].items():pooled[k].update(v)
            for a,v in s['bill'].items():b[a].update(v)
    assert sum((s['cost'] for s in src),Counter())==exitdata['cost']
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(['stage','method','tasks','sent','named_safe_rescues','lost_any_prior_goal','net','both_goals','timely','intact'])
        for stage in cfg['stages']:
            for a in AR:
                v=pooled['held/'+a+str(stage)];w.writerow([stage,a,*[v[k] for k in ('n','sent','rescue','harm','net','both','timely','intact')]])
        for a in ['B','K',*AR]:
            v=pooled['held/'+(a+'_kept' if a in AR else a)];w.writerow(['retained',a,*[v[k] for k in ('n','sent','rescue','harm','net','both','timely','intact')]])
    save(E/'results.json',dict(native=exitdata,bill=b,pooled=pooled,sources=src));print('sealed and audited',exitdata['cost'],'probes',pooled['probe/early/opportunity']['n'],flush=True)
if __name__=='__main__':main()
