"""Read-only reconstruction: route choices, paid effects, pre-outcome forecasts and end-to-end policy."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys,json,csv,hashlib
E=Path(__file__).resolve().parent;R=E/'run1';ROOT=E.parents[2];P=E.parent/'future_practice_value_v345';W=E.parent/'response_guided_retry_v344';V=E.parent/'owner_referral_v343'
sys.path.insert(0,str(P))
from analyze345 import rd,save,stream,data,soft,close,school,action,goal,reward,tally,matrix,up,table,eligible,audit_path,response,netscores,prior_decision
import numpy as np
C=rd(E/'contract.json');AR='LNAFU';B=C['block'];LAST=C['stages'][-1];stagekey=str(LAST)
def prob(x,p0,net):
    h=np.tanh(x@net['0.weight'].T+net['0.bias'])
    l=(h@net['2.weight'].T+net['2.bias']).reshape(-1,4,2,3)
    return soft(l+np.log(np.maximum(p0,1e-7)))
def val(p):
    return np.column_stack((np.zeros(len(p)),(p[...,0]-p[...,1]).reshape(len(p),8)))
def select_probs(p,c):
    return np.array([0.,0.,1.]) if c==0 else p[(int(c)-1)//2,(int(c)-1)%2]
def credit_metrics(s,p0,p1,u0,u1):
    d0=p0[0]-p0[1];d1=p1[0]-p1[1];d=d1-d0;actual=u1-u0
    s.update(n=1,sse=float((d-actual)**2),absolute=float(abs(d-actual)),predicted=float(d),total=actual,sign=int(np.sign(d)==np.sign(actual)),wrong_direction=int(d*actual<0))
def native(i):
    raw=defaultdict(dict);completed={};frames={};phs={};pre={};asks={};sched={};meas={};waves={};wb=[];openings={};probes={};skip={};keep=None;origin=None;end=None;after=False;wcur=None;closed=False;pk=False
    S=defaultdict(Counter)
    for l in stream(R/f'{i}.jsonl.gz'):
        ev=l['ev'];r=l.get('r')
        if ev=='origin':origin=l
        elif ev=='begin_round':
            assert wcur is None;wcur=l['j'];waves[wcur]=l;closed=False;wb=[]
        elif ev=='pre':
            assert wcur is not None and not closed and r not in raw;pre[r]=l
        elif ev=='ask':
            assert set(raw[r])=={None,pre[r]['first']} and r not in asks;asks[r]=l
        elif ev=='schedule':
            assert wcur is not None and not closed and r in asks and set(raw[r])=={None,pre[r]['first'],*asks[r]['selected'].values()}
            w=l['witness'];assert l['before']!=l['after'] and w not in raw and w not in wb and w in waves[wcur]['later']
            sched[r]=l;wb.append(w)
        elif ev=='round_sealed':
            assert l['j']==wcur and not closed and l['witnesses']==wb;waves[wcur]['queued']=wb;closed=True
        elif ev=='feedback_measured':
            assert closed and r in wb and set(raw[r])=={None,action(l['before']),action(l['after'])};meas[r]=l
        elif ev=='round_fit':
            assert l['j']==wcur and closed and l['n']==len(wb) and all(w in meas for w in wb) and (l['loss'] is None)==(len(wb)==0)
            wcur=None
        elif ev=='sealed':
            if l['ph']=='held':assert keep
            assert not any(w in raw for w in l['rr']);openings[l['ph']]=l
        elif ev=='keep':assert 'whole' in openings and 'held' not in openings;keep=l
        elif ev=='probe_ask':
            assert set(raw[r])=={None,l['first']};probes[r]=l
        elif ev=='probe_skip':
            assert set(raw[r])=={None,l['first']};skip[r]=l
        elif ev=='probe_sealed':
            assert l['count']==len(probes)+len(skip);pk=True
        elif ev=='end':end=l
        elif ev=='path':
            audit_path(l);ph=l['phase'];b=l['rc']['b'];t=l['tr'];pb=(l['rc']['x'],l['rc']['k'])
            if r in completed:assert completed[r]==pb and phs[r]==ph
            completed[r]=pb;phs[r]=ph
            assert b not in raw[r]
            if ph=='practice':
                assert wcur is not None and not closed and r in pre
                if b not in (None,pre[r]['first']):assert r in asks and b in asks[r]['selected'].values()
            if ph=='feedback':assert closed and r in wb and r not in meas
            if ph in ('whole','held'):assert ph in openings
            if ph=='judge':assert pk
            if ph=='probe' and len(raw[r])>=2:assert r in probes
            if ph in ('practice','probe') and len(raw[r])<2:frames[r,b]=response(t)
            raw[r][b]=(l['z'],len(t),tuple(row[2] for row in t));S['physical/'+ph].update(episodes=1,steps=len(t))
    assert end and origin and keep and wcur is None
    return S,raw,completed,phs,frames,pre,asks,sched,meas,waves,openings,probes,skip,keep,origin,end

def analyze(i):
    S,out,public,phs,frames,pre,asks,sched,meas,waves,opens,probe,skip,keep,origin,end=native(i)
    bill={a:Counter() for a in AR};ex={}
    def buy(r,b,aa=AR):
        for a in aa:bill[a].update(episodes=1,steps=out[r][b][1])
    M0=data(R/f'{i}_basis.npz');prior=data(W/'run1'/f'{i}_common.npz');BKS={};row={}
    for ph,(off,n) in C['banks'].items():
        z=BKS[ph]=data(R/f'{i}_{ph}_public.npz');rr=z['rr'];assert len(rr)==3*n;assert all(int(r) not in row for r in rr)
        row.update({int(r):(ph,j) for j,r in enumerate(rr)})
        if ph!='feedback':assert all(phs[r]==ph for r in rr)
        for j,r in enumerate(rr):
            if r not in public:continue
            x,k=public[r];assert k==z['k'][j];close(np.tanh(np.array(x[1:8],dtype='f')/4),z['X'][j,:7])
            assert np.array_equal(z['X'][j,7:],np.eye(4)[k])
        x=z['X'];h=x
        for l in (0,2):h=np.tanh(h@prior[f'{l}.weight'].T+prior[f'{l}.bias'])
        raw=(np.column_stack((x,h)).astype(float)-M0['mean'])@M0['proj'];close(np.column_stack((np.ones(len(x)),raw)),z['phi'])
        o=h@prior['4.weight'].T+prior['4.bias'];pz=soft(o[:,:4]);cy=soft(o[:,4:].reshape(-1,4,4,4))
        z['p0']=np.stack([np.einsum('nz,nbzy,zyg->nbg',pz,cy,table==t) for t in (1,-1,0)],axis=-1)
        close(val(z['p0'])[:,1:].reshape(-1,4,2),z['q'])
    assert len(out)==sum(len(v['rr']) for k,v in BKS.items() if k!='feedback')+len(meas)
    H=BKS['memory'];VW=BKS['practice'];FB=BKS['feedback'];J=BKS['judge'];XP=BKS['probe']
    z0,y0,history,_=school(H,out);zj,yj,judge,jharm=school(J,out)
    for r in H['rr']:
        for b in out[r]:buy(r,b)
    # Recompute the frozen first and complete-receipt forecasts without the live runner.
    items=[]
    for bank,lst,ev in ((VW,asks,pre),(XP,probe,probe|skip)):
        ref,_=prior_decision(V/'run1'/f'{i}_D_final.npz',bank['X'],bank['k'])
        items0=[]
        for j,r in enumerate(bank['rr']):
            b=ev[r]['first'];assert ref['b'][j]==b
            if r in lst and lst[r].get('py') is not None:
                l=lst[r];z=out[r][None][0];y=out[r][b][0];assert l['z']==z and l['y1']==y
                items0.append((l,np.r_[bank['X'][j],np.eye(4,dtype='f')[[b,z,y]].reshape(-1)],np.column_stack((frames[r,None],frames[r,b]))))
        items+=items0
    for j in range(0,len(items),192):
        g=items[j:j+192];p=netscores(i,'F',np.stack([r[1] for r in g]),np.stack([r[2] for r in g]))[1]
        close(p,[r[0]['py'] for r in g]);S['audit'].update(receipt_predictions=len(g))

    mt=C['ridge'];dd=H['phi'].shape[1]
    base=[[],[]]
    for b in range(4):
        select=H['k']!=b;x=H['phi'][select];coef=table[z0,y0[:,b]]-H['q'][:,b]
        base[0].append(x.T@x+mt*np.eye(dd));base[1].append(x.T@coef[select])
    p00=np.linalg.inv(base[0]);bb=np.linalg.solve(np.array(base[0]),np.array(base[1]));stud={a:[p00.copy(),bb.copy()] for a in AR};sn={}
    def ck(n):
        ws=data(R/f'{i}_student_{n}.npz')
        for a,(p,beta) in stud.items():
            close(ws[a+'_P'],p);close(ws[a+'_beta'],beta)
        sn[n]=ws;S['audit'].update(actor_checkpoints=len(stud))
    ck(0)
    c0=data(R/f'{i}_credit_0.npz');previous=c0;rg=np.random.default_rng((C['seed']+i)*71);wg=np.random.default_rng((C['seed']+i)*71+1)
    for step in range(1,len(waves)+1):
        l=waves[step];begin=(step-1)*B;n=begin+B;ab=range(begin,n);ss=slice(begin,n);uids=FB['rr'][ss]
        assert l['practice']==VW['rr'][ss].tolist() and l['later']==uids.tolist();assert l['look']==(VW['rr'][max(0,begin-2*B):begin].tolist() if begin else H['rr'].tolist())
        available=np.ones(B,bool)
        probs={a:prob(FB['X'][ss],FB['p0'][ss],p) for a,p in (('L',previous),('N',c0))}
        for j in ab:
            r=VW['rr'][j];f,q=VW['phi'][j],VW['q'][j];h=pre[r];w=asks[r];b1=h['first'];k=VW['k'][j];rr=sorted(set(range(4))-{b1,int(k)});z=out[r][None][0];y1=out[r][b1][0];gs=eligible(z,y1)
            assert h['blind']==bool(rg.random()<C['blind_fraction']) and h['uniform']==int(rg.choice(rr))
            assert bool(gs)==w['eligible'] and rr==w['alt'] and z==w['z'] and y1==w['y1']
            assert set(out[r])=={None,b1,*w['selected'].values()}
            S['practice/count'].update(n=1,eligible=bool(gs),blind=h['blind'],bought=bool(w['selected']))
            buy(r,None);buy(r,b1)
            for p,beta in stud.values():up(p,beta,f,q,b1,z,y1,1.)
            if not w['selected']:
                assert not gs and not h['blind'] and r not in sched;continue
            assert set(w['selected'])==set(AR)
            if gs:
                py=np.array(w['py']);_,f0,gg=max((sum(py[b,yy] for yy in range(4) if reward(z,yy,g)==1),-b,-g) for b in rr for g in gs);f0=-f0
                assert f0==w['fav']['F']
                S['practice/decision'].update(n=1,L_not_N=w['fav']['L']!=w['fav']['N'],L_not_A=w['fav']['L']!=w['fav']['A'],L_not_F=w['fav']['L']!=f0,Lpaid_not_N=w['selected']['L']!=w['selected']['N'])
                for a in 'LNA':
                    u=w['score'][a]
                    assert w['fav'][a]==(f0 if u[0]==u[1] else rr[int(u[1]>u[0])])
                preL=matrix(FB['q'][ss],FB['phi'][ss],stud['L'][1],FB['k'][ss]).argmax(1)
            for a,b in w['selected'].items():
                p,beta=stud[a];yy=out[r][b][0];wt=w['weights'][a];assert b in rr
                assert b==(h['uniform'] if (h['blind'] or a=='U') else w['fav'][a])
                assert wt==(2. if not gs else 1. if a=='U' else .5/(.75 if b==w['fav'][a] else .25))
                buy(r,b,a);up(p,beta,f,q,b,z,yy,wt)
                if gs:
                    gr=-max((sum(py[b,y2] for y2 in range(4) if reward(z,y2,g)==1),-g) for g in gs)[1]
                    assert w['gs'][a]==gr;S['practice/trial/'+a].update(tally(z,yy,gr))
            if gs:
                postL=matrix(FB['q'][ss],FB['phi'][ss],stud['L'][1],FB['k'][ss]).argmax(1);options=np.flatnonzero((preL!=postL)&available)
                assert bool(len(options))==(r in sched)
                if len(options):
                    ix=int(wg.choice(options));a0=int(preL[ix]);a1=int(postL[ix]);available[ix]=False;sc=sched[r];wr=int(uids[ix]);obs=meas[wr]
                    assert [wr,a0,a1,len(options)]==[sc['witness'],sc['before'],sc['after'],sc['among']]
                    assert obs['practice']==r and [obs['before'],obs['after']]==[a0,a1]
                    zW=out[wr][None][0];yo=out[wr][action(a0)][0];yn=out[wr][action(a1)][0];un=reward(zW,yn,goal(a1));uo=reward(zW,yo,goal(a0))
                    assert [zW,yo,yn,un-uo]==[obs['z'],obs['old_y'],obs['new_y'],obs['delta']]
                    stage=('first' if step==1 else 'early' if step<=4 else 'mid' if step<=8 else 'late')
                    S['feedback/actual'].update(n=1,positive=un>uo,negative=un<uo,zero=un==uo,net=un-uo,real_route=out[wr][action(a0)][2]!=out[wr][action(a1)][2],changed_message=action(a0)!=action(a1),goals_net=yn.bit_count()-yo.bit_count())
                    for a,p in probs.items():
                        p0=select_probs(p[ix],a0);p1=select_probs(p[ix],a1);close([p0,p1],sc['p'][a])
                        for key in ('feedback/cal/'+a,'feedback/'+stage+'/'+a):credit_metrics(S[key],p0,p1,uo,un)
        for r in l['queued']:
            j=row[r][1];z=out[r][None][0]
            for b in sorted(out[r],key=lambda a: -1 if a is None else a):
                buy(r,b)
                if b is not None:
                    for p,beta in stud.values():up(p,beta,FB['phi'][j],FB['q'][j],b,z,out[r][b][0],1.)
        # Fit only happens after the sealed witness slate completes.
        qnew=data(R/f'{i}_credit_{step}.npz');same=all(np.array_equal(qnew[k],previous[k]) for k in qnew)
        assert bool(l['queued'])!=same
        S['audit'].update(rounds=1,meta_updates=not same,feedback_forecasts=len(l['queued'])*2)
        previous=qnew
        if n in C['stages']:ck(n)

    for ph in ('whole','held'):
        bk=BKS[ph];rr=bk['rr'];plans=opens[ph]['plans'];assert rr.tolist()==opens[ph]['rr']
        for n,ws in sn.items():
            if ph=='whole' and n!=LAST:continue
            for a in AR:
                expected=matrix(bk['q'],bk['phi'],ws[a+'_beta'],bk['k']).argmax(1)
                assert np.array_equal(expected,plans[a+str(n)]);S['audit'].update(opening_decisions=len(rr))
        active=False
        if origin['prior_K']=='F':
            wp=W/'run1'/f'{i}_F_opening.npz';cp=W/'run1'/f'{i}_F_verify.npz';active=True
        elif origin['prior_K']=='K' and rd(V/'run1'/f'{i}.json')['kept']['D']:
            wp=V/'run1'/f'{i}_D_final.npz';cp=V/'run1'/f'{i}_D_verify.npz';active=True
        kk=np.zeros(len(rr),int)
        if active:
            ap,_=prior_decision(wp,bk['X'],bk['k'],cal=cp);kk=np.where(ap['q'][:,0]>ap['q'][:,1],1+2*ap['b']+(ap['g']==2),0)
        assert np.array_equal(kk,plans['K'])
        jp=kk if origin['J']=='K' else np.zeros(len(rr),int)
        if origin['J']=='U':
            v0=data(P/'run1'/f'{i}_basis.npz');vs=data(P/'run1'/f'{i}_student_{LAST}.npz');h=bk['X']
            for layer in (0,2):h=np.tanh(h@prior[f'{layer}.weight'].T+prior[f'{layer}.bias'])
            p=np.column_stack((np.ones(len(rr)),(np.column_stack((bk['X'],h))-v0['mean'])@v0['proj']))
            jp=matrix(bk['q'],p,vs['U_beta'],bk['k']).argmax(1)
        assert np.array_equal(jp,plans['J'])
        for j,r in enumerate(rr):
            row0={a:c[j] for a,c in plans.items()};row0['B']=0;z=out[r][None][0]
            if ph=='held':
                for arm,ch in keep['kept'].items():row0[arm+'_kept']=row0[arm+stagekey if ch==arm else ch]
            val0={}
            for a,pc in row0.items():
                y=out[r][action(pc)][0];one=tally(z,y,goal(pc));S[ph+'/'+a].update(one);val0[a]=one
            if ph=='whole':
                for a in AR:
                    for key in ('B','K',a+stagekey):buy(r,action(row0[key]),a)
            else:
                for suffix in (stagekey,'_kept'):
                    a='L'+suffix
                    for b in ('N','A','F','U','K','J'):
                        key=b+suffix if b in AR else b;d=val0[a]['net']-val0[key]['net']
                        S['held/pair/'+suffix+'/L-'+b].update(n=1,different=row0[a]!=row0[key],better=d>0,worse=d<0,tie=d==0,net=d,both=val0[a]['both']-val0[key]['both'])
    points={a:S['whole/'+(a+stagekey if a in AR else a)]['net'] for a in ('B','K','J',*AR)}
    assert points==keep['score'] and {a:max(('K','B',a),key=points.get) for a in AR}==keep['kept']
    assert all(bill[a]==end['bill'][a] for a in AR)

    PNL={};last=slice(-2*B,None)
    for a,pp in (('L',previous),('N',c0)):
        PNL[a]=(VW['phi'][last],VW['q'][last],VW['k'][last],val(prob(VW['X'][last],VW['p0'][last],pp)))
    PNL['A']=(H['phi'],H['q'],H['k'],history)
    wh={a:prob(J['X'],J['p0'],p) for a,p in (('L',previous),('N',c0))}
    Wmodel=val(wh['L'])
    jix=np.arange(len(J['rr']));exec_ids=np.empty((len(jix),9),int);yyvals=np.empty_like(exec_ids)
    for j,r in enumerate(J['rr']):
        vals={};kk=int(J['k'][j])
        for c in range(9):
            b=action(c);trip=out[r][None if b==kk else b];finger=trip[2]
            if finger not in vals:vals[finger]=len(vals)
            exec_ids[j,c]=vals[finger];yyvals[j,c]=trip[0]
    rg=np.random.default_rng((C['seed']+i)*71+2);deltas=[];base=sn[LAST]
    for j,r in enumerate(XP['rr']):
        if r in skip:
            assert len(out[r])==2 and not eligible(out[r][None][0],out[r][skip[r]['first']][0]);continue
        l=probe[r];b1=l['first'];z=l['z'];y1=l['y1'];alt=l['alt'];gg=eligible(z,y1)
        assert gg and sorted(set(range(4))-{int(XP['k'][j]),b1})==alt and set(out[r])=={None,b1,*alt}
        x=XP['phi'][j];q=XP['q'][j];py=np.array(l['py']);P0=base['U_P'].copy();be=base['U_beta'].copy()
        up(P0,be,x,q,b1,z,y1,1.)
        curr={a:matrix(q0,f,be,k).argmax(1) for a,(f,q0,k,_) in PNL.items()}
        jc=matrix(J['q'],J['phi'],be,J['k']).argmax(1)
        valW={};forecast={};traj={};diagnostic={}
        for b in alt:
            v0=P0[b]@x;gain=v0/(1+x@v0);actual=out[r][b][0];trialvalues={a:0. for a in PNL};w_hat=[];w_fact=[]
            for y in range(4):
                new=be.copy();new[b]+=gain[:,None]*(table[z,y]-q[b]-x@be[b])
                for a,(f0,q0,k0,u0) in PNL.items():
                    c1=matrix(q0,f0,new,k0).argmax(1);ix=np.arange(len(c1))
                    trialvalues[a]+=py[b,y]*float((u0[ix,c1]-u0[ix,curr[a]]).sum())
                ca=matrix(J['q'],J['phi'],new,J['k']).argmax(1);df=judge[jix,ca]-judge[jix,jc]
                w_hat.append(float((Wmodel[jix,ca]-Wmodel[jix,jc]).sum()));w_fact.append(int(df.sum()))
                if y==actual:
                    dh=jharm[jix,ca]-jharm[jix,jc];physical=exec_ids[jix,ca]!=exec_ids[jix,jc]
                    valW[b]=dict(net=int(df.sum()),harm=int(dh.sum()),rescue=int((df+dh).sum()),switches=int((ca!=jc).sum()),actual_switches=int(physical.sum()),actual_net=int(df[physical].sum()),both=int(((yyvals[jix,ca]==3).astype(int)-(yyvals[jix,jc]==3)).sum()))
                    traj[b]=(ca,df,physical)
                    for ix in np.flatnonzero(ca!=jc):
                        for a,p in wh.items():credit_metrics(S['probe/cal/'+a],select_probs(p[ix],jc[ix]),select_probs(p[ix],ca[ix]),int(judge[ix,jc[ix]]),int(judge[ix,ca[ix]]))
            forecast[b]=trialvalues
            diagnostic[b]=dict(same_openings=py[b]@w_hat,known_trial=w_hat[actual],known_effect=py[b]@w_fact)
        _,b0,g0=max((sum(py[b,ys] for ys in range(4) if reward(z,ys,g)==1),-b,-g) for b in alt for g in gg)
        assert -b0==l['fav']['F'] and l['fav']['U']==int(rg.choice(alt))
        for a in PNL:
            close([forecast[b][a] for b in alt],l['score'][a]);s0,s1=l['score'][a];assert l['fav'][a]==(-b0 if s0==s1 else alt[int(s1>s0)])
        for a,b in l['fav'].items():
            vv=valW[b];n0=vv['net'];S['probe/'+a].update(n=1,witnesses=len(jix),positive=n0>0,negative=n0<0,zero=n0==0,**vv)
            g=-max((sum(py[b,ys] for ys in range(4) if reward(z,ys,gr)==1),-gr) for gr in gg)[1];trial=reward(z,out[r][b][0],g)
            S['probe/'+a+'/on_trial_'+str(trial)].update(n=1,positive=n0>0,negative=n0<0,net=n0,switches=vv['actual_switches'])
        b=l['fav']['L'];d0=valW[b]['net'];mx=max(vv['net'] for vv in valW.values())
        S['probe/opportunity'].update(n=1,distinct=valW[alt[0]]['net']!=valW[alt[1]]['net'],possible=mx>0,best=mx)
        for key in diagnostic[alt[0]]:
            x0,x1=[diagnostic[b1][key] for b1 in alt]
            picked=-b0 if x0==x1 else alt[int(x1>x0)]
            n1=valW[picked]['net'];S['diagnostic/'+key].update(n=1,net=n1,vs_L=n1-d0,different=picked!=b)
        for a in 'NAFU':
            b2=l['fav'][a];d=d0-valW[b2]['net'];S['probe/pair/L-'+a].update(n=1,different=b!=b2,better=d>0,worse=d<0,tie=d==0,net=d)
            if a=='N' and d!=0:
                key='L_better' if d>0 else 'L_worse';ca,df,sw=traj[b];hits=np.flatnonzero(sw&((df>0) if d>0 else (df<0)))
                if key not in ex and len(hits):
                    w=int(hits[0]);wr=int(J['rr'][w]);ex[key]=dict(practice=int(r),B=z,first=b1,first_y=y1,L=b,N=b2,L_y=out[r][b][0],N_y=out[r][b2][0],L_future=d0,N_future=valW[b2]['net'],judge=wr,judge_B=int(zj[w]),before=int(jc[w]),after=int(ca[w]),before_y=int(yyvals[w,jc[w]]),after_y=int(yyvals[w,ca[w]]),before_path=list(out[wr][action(jc[w])][2]),after_path=list(out[wr][action(ca[w])][2]))
        deltas.append([int(r),z,y1,*[l['fav'][a] for a in AR],*[valW[l['fav'][a]]['net'] for a in AR]])
    assert sum((t for k,t in S.items() if k.startswith('physical/')),Counter())==end['cost']
    return dict(i=i,world=end['world'],kept=keep['kept'],score=points,bill=bill,cost=end['cost'],stats=S,examples=ex,detail=deltas)
def main():
    info=rd(R/'exit.json');assert info['complete']
    for p,h in rd(R/'start.json')['pins'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    with ProcessPoolExecutor(max_workers=C['workers']) as p:src=list(p.map(analyze,C['sources']))
    S=defaultdict(Counter);bill=defaultdict(Counter)
    with (E/'probe_pairs.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['source','root','reference','first',*[a+'_move' for a in AR],*[a+'_difference' for a in AR]])
        for o in src:
            for row in o.pop('detail'):w.writerow([o['i'],*row])
            for a,b in o['bill'].items():bill[a].update(b)
            for k,s in o['stats'].items():S[k].update(s)
    assert sum((Counter(o['cost']) for o in src),Counter())==info['cost']
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);fields=('n','sent','rescue','harm','net','both','timely','intact');w.writerow(['stage','method',*fields])
        for n in C['stages']:
            for a in AR:w.writerow([n,a,*[S['held/'+a+str(n)][k] for k in fields]])
        for a in 'BKJ'+AR:w.writerow(['retained',a,*[S['held/'+(a+'_kept' if a in AR else a)][k] for k in fields]])
    save(E/'results.json',dict(native=info,bill=bill,pooled=S,sources=src));print('verified',info['cost'],'audit',S['audit'],flush=True)
if __name__=='__main__':main()
