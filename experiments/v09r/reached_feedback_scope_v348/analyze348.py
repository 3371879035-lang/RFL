"""Independently read actual steps, reached input, paid trial ledger and new policy decisions."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import sys,csv,hashlib
E=Path(__file__).resolve().parent;R=E/'run1';ROOT=E.parents[2];P=E.parent/'scoped_contrast_feedback_v347';V346=E.parent/'transfer_feedback_learner_v346';V344=E.parent/'response_guided_retry_v344';V343=E.parent/'owner_referral_v343'
sys.path.insert(0,str(P));from analyze347 import rd,save,stream,data,close,nn,policy,predictions,soft,TAB,ys,I,tally,dec,target,prior_decision,matrix
import numpy as np
C=rd(E/'contract.json');T=C['at'];AR=C['arms'];B=C['block'];LAST=C['stages'][-1]
def xparts(s):
    ox,cx,hw=s['open'],s['now'],s['h'];a=np.eye(4,dtype='f')
    return np.r_[np.tanh(np.array(ox[1:8],dtype='f')/4),a[s['ko']],a[s['k']],np.tanh(np.array(cx[1:8],dtype='f')/4),a[cx[8]],*[np.r_[a[p],m/3,np.tanh(d/4),a0,a1] for p,m,d,a0,a1 in hw]].astype('f')
def model(w,x,h,p,mode):
    xx=x.copy()
    if mode=='O':xx[:,15:]=0.
    if mode=='S':xx[:,26:]=0.
    l,_=nn(w,np.column_stack((xx,h)))
    rho=1/(1+np.exp(-l[:,4:20].reshape(-1,4,4)));direction=soft(l[:,20:].reshape(-1,4,4,3))
    return soft(l[:,:4]+p),rho,direction
def full_policy(tab,k):
    p,r,d=tab
    cond=r[...,None]*np.einsum('nbzd,zdy->nbzy',d,I)+(1-r[...,None])*np.eye(4)
    v=np.einsum('nz,nbzy,zyg->nbg',p,cond,TAB).reshape(len(k),8)
    v=np.column_stack((np.zeros(len(k)),v))
    v[np.arange(len(k)),1+2*k]=-np.inf;v[np.arange(len(k)),2+2*k]=-np.inf
    return v.argmax(1)
def analysis(i):
    S=defaultdict(Counter);out=defaultdict(dict);arr={};phase={};blocks=[];block=None;seal={};adopt=None;end=None;origin=None
    for q in stream(R/f'{i}.jsonl.gz'):
        e=q['ev'];r=q.get('r')
        if e=='origin':origin=q
        elif e=='arrive':
            assert r not in arr and r not in out;arr[r]=q['obs'];phase[r]=q['ph']
        elif e=='warm_paid':
            assert all(r in arr and r not in out for r in q['ids'])
            block=dict(step=0,ids=q['ids'],tickets=[],ordinary=None);blocks.append(block)
        elif e=='practice_start':
            assert 'fit' in block and all(r in arr and r not in out for r in q['ids'])
            block=dict(step=q['step'],ids=q['ids'],tickets=[],ordinary=q['ordinary'],order=dict(zip(q['ids'],q['ordinary'])),picks=set(),sealed=False);blocks.append(block)
        elif e=='ticket':
            assert not block['sealed'] and all(set(out[r0])=={None} for r0,b in q['menu'])
            block['tickets'].append(q)
            for k in q['pick'].values():block['picks'].add(tuple(q['menu'][k]))
        elif e=='practice_sealed':
            assert block['step']==q['step'] and q['groups']==len(block['tickets']) and all(None in out[r] for r in block['ids']);block['sealed']=True
        elif e=='fit':
            assert block['step']==q['step'] and (not q['step'] or block['sealed']);block['fit']=q
        elif e=='opening_sealed':
            assert all(r in arr and r not in out for r in q['ids'])
            assert not q['ph'].startswith('held') or adopt is not None;seal[q['ph']]=q
        elif e=='keep':
            assert 'whole_near' in seal and 'whole_tight' in seal and not any(p.startswith('held') for p in seal);adopt=q
        elif e=='end':end=q
        elif e=='path':
            ph=q['ph'];rc=q['rc'];t=rc['t'];tr=q['tr'];z=q['z'];b=rc['b'];key=b if t==T else 'early'
            assert r in arr and (phase[r]==ph or ph=='identity') and len(tr)>t
            assert all(x[0][0]==j for j,x in enumerate(tr))
            y=int(not any(x[7] for x in tr) and not any(tr[-1][8]))+2*int(not any(x[6] for x in tr));assert y==z
            assert tr[t][:3]==[rc['x'],rc['k'],rc['executed']] and rc['submitted']==(rc['k'] if b is None else b) and b!=rc['k']
            assert key not in out[r];o=arr[r]
            if t==T:
                assert [tr[0][0],tr[0][1],tr[t][0],tr[t][1]]==[o['open'],o['ko'],o['now'],o['k']]
                assert [[x[2],x[4],x[5]-x[0][1],x[6],x[7]] for x in tr[:T]]==o['h']
                if key is not None:assert None in out[r] and tr[:T]==out[r][None]['tr'][:T]
            else:assert t==0 and tr[0][:2]==[o['open'],o['ko']]
            if ph.startswith(('whole','held')):assert ph in seal
            if ph=='practice':
                assert block['step'] and r in block['order'] and (b is None or b==block['order'][r] or (block['sealed'] and (r,b) in block['picks']))
            out[r][key]=q;S['physical/'+ph].update(episodes=1,steps=len(tr))
    assert origin and end and adopt and len(out)==len(arr)
    bids={a:Counter() for a in AR};known={a:np.zeros((4,4,4,2,2),int) for a in 'AU'}
    def pay(a,r,k):bids[a].update(episodes=1,steps=len(out[r][k]['tr']))
    pre=data(V344/'run1'/f'{i}_common.npz');banks={};lookup={}
    for ph,(off,n) in C['banks'].items():
        bk=data(R/f'{i}_{ph}.npz');rr=bk['rr'];assert len(rr)==3*n
        assert all(phase[r]==ph and arr[r]['k']==k for r,k in zip(rr,bk['k']))
        close(np.stack([xparts(arr[r]) for r in rr]),bk['X'])
        h1,h2=nn(pre,bk['X'][:,:11]);bk.update(hi=h2,p0=h1[:,:4]);banks[ph]=bk
        lookup.update({r:i0 for i0,r in enumerate(rr)})
    snaps={t:{a:data(R/f'{i}_{a}_{t}.npz') for a in AR} for t in C['stages']}
    r1,r2=[np.random.default_rng((C['seed']+i)*79+j) for j in (2,3)]
    for batch in blocks:
        step=batch['step'];rr=batch['ids'];z=[out[r][None]['z'] for r in rr];k=[arr[r]['k'] for r in rr]
        acts={a:defaultdict(set) for a in 'AU'}
        if not step:
            assert rr==banks['memory']['rr'].tolist()
            for r,k0 in zip(rr,k):
                assert set(out[r])=={None,*[b for b in range(4) if b!=k0]}|({'early'} if r==rr[0] else set())
                if r==rr[0]:assert out[r]['early']['tr']==out[r][None]['tr']
                for a in 'AU':acts[a][r].update(b for b in out[r] if isinstance(b,int))
        else:
            assert rr==banks['practice']['rr'][step-B:step].tolist()
            plan=batch['ordinary'];assert plan==[int((b0+r2.integers(1,4))%4) if r2.random()<C['ordinary_probe_fraction'] else None for b0 in k]
            gr=defaultdict(list)
            for j,(r,k0,z0,o0) in enumerate(zip(rr,k,z,plan)):
                S['practice/roots'].update(n=1,ordinary=int(o0 is not None),success_without_diagnosis=int(z0==3 and o0 is None))
                if o0 is not None:
                    for a in 'AU':acts[a][r].add(o0)
                elif z0!=3:gr[k0,z0].append(j)
                elif z0==3:assert set(out[r])=={None}
            def matches():
                for key,jj in sorted(gr.items()):
                    r1.shuffle(jj)
                    for j in range(0,len(jj),2):yield key,jj[j:j+2]
            assert sum((len(js)+1)//2 for js in gr.values())==len(batch['tickets'])
            for (((k0,z0),js),ticket) in zip(matches(),batch['tickets']):
                assert ticket['topic']==[k0,z0] and ticket['index']==js
                opts=[[rr[j],b] for j in js for b in range(4) if b!=k0];assert ticket['menu']==opts
                pp=[]
                for u,((r,b),(r0,r_,d0,d1)) in enumerate(zip(opts,ticket['forecast'])):
                    a=np.array(d0);h=np.array(d1);mix=(a+h)/2;change=(r0+r_)/2
                    info=float((np.sum(a*np.log(a/mix))+np.sum(h*np.log(h/mix)))*change/2)
                    available=[j for j in range(2) if not z0&(1<<j)]
                    dmean=h@TAB[z0,ys[z0]]
                    g=max(available,key=lambda j:(min(known['A'][k0,b,z0,j])>0,dmean[j],-j))
                    t=ticket['score'][u];conflict=bool(min(known['A'][k0,b,z0,g])>0)
                    assert t['goal']==1<<g and t['counts']==known['A'][k0,b,z0,g].tolist() and t['conflict']==conflict
                    close([t['score'],t['changes'],t['open'],t['live']],[info,change,a@TAB[z0,ys[z0],g],dmean[g]])
                    pp.append((conflict,t['score'],t['changes']))
                n=len(opts);rrnk=r1.permutation(n).tolist();af=max(rrnk,key=lambda j:pp[j]);uf=int(r1.integers(n));blind=bool(r1.random()<C['active_blind'])
                assert ticket['order']==rrnk and ticket['blind']==blind and ticket['fav']==dict(A=af,U=uf)
                assert ticket['pick']==dict(A=uf if blind else af,U=uf)
                assert ticket['weight']['A']==(1/n)/(C['active_blind']/n+(1-C['active_blind'])*(ticket['pick']['A']==af)) and ticket['weight']['U']==1.
                pa=ticket['pick']['A'];pu=ticket['pick']['U'];s0=S['practice/tickets']
                s0.update(n=1,has_factual_conflict=int(any(x[0] for x in pp)),diff=pa!=pu,other_root=opts[pa][0]!=opts[pu][0])
                for a,j in ticket['pick'].items():
                    r,b=opts[j];g=ticket['score'][j]['goal'];acts[a][r].add(b);y=out[r][b]['z']
                    S['practice/path/'+a].update(tally(z0,y,g));S['practice/path/'+a].update(revisited=int(pp[j][0]),changed=int(y!=z0))
        for r,k0,z0 in zip(rr,k,z):
            assert (set(out[r])-{None,'early'})==set.union(*(acts[a][r] for a in 'AU'))
            for a in 'AU':
                for b in acts[a][r]:
                    y=out[r][b]['z']
                    for g in range(2):
                        value=TAB[z0,y,g]
                        if value:known[a][k0,b,z0,g,int(value<0)]+=1
                for name in AR:
                    if name[0]==a:
                        pay(name,r,None)
                        for b in acts[a][r]:pay(name,r,b)
        for a in 'AU':assert np.array_equal(known[a],batch['fit']['books'][a])
        assert all(bids[a]==batch['fit']['bill'][a] for a in AR);S['audit'].update(blocks=1,tickets=len(batch['tickets']))
    points={a:0 for a in (*AR,'B','K')};examples={}
    for ph,q in seal.items():
        bk=banks[ph];rr=bk['rr'];x=bk['X'];hi=bk['hi'];p0=bk['p0'];k=bk['k'];near,tier=ph.split('_');held=near=='held';ss=q['plans'];assert rr.tolist()==q['ids']
        for t in C['stages'] if held else (LAST,):
            for a in AR:
                d=model(snaps[t][a],x,hi,p0,a[1]);outc=full_policy(d,k)
                assert np.array_equal(outc,ss[a+str(t)]);S['audit'].update(real_context_decisions=len(k))
        ko=np.array([arr[r]['ko'] for r in rr]);xo=x[:,:11];v0=np.zeros(len(ko),int)
        if origin['K347']=='A':
            old=data(P/'run1'/f'{i}_A_4608.npz');v0=policy(predictions(xo,ko,old,pre),old['w'],ko).argmax(1)
        elif origin['K347']=='K':
            if origin['K346']=='L':
                old=data(V346/'run1'/f'{i}_student_2304.npz');basis=data(V346/'run1'/f'{i}_basis.npz')
                h,_=nn(pre,xo);f=np.column_stack((np.ones(len(ko)),(np.column_stack((xo,hi))-basis['mean'])@basis['proj']))
                pz=soft(h[:,:4]);y=soft(h[:,4:].reshape(-1,4,4,4));v0=matrix(np.einsum('nz,nbzy,zyg->nbg',pz,y,TAB),f,old['L_beta'],ko).argmax(1)
            elif origin['K346']=='K':
                if origin['older']=='F':
                    w=V344/'run1'/f'{i}_F_opening.npz';v=V344/'run1'/f'{i}_F_verify.npz'
                elif origin['older']=='K' and rd(V343/'run1'/f'{i}.json')['kept']['D']:
                    w=V343/'run1'/f'{i}_D_final.npz';v=V343/'run1'/f'{i}_D_verify.npz'
                else:w=None
                if w:
                    pr,_=prior_decision(w,xo,ko,cal=v);v0=np.where(pr['q'][:,0]>pr['q'][:,1],1+2*pr['b']+(pr['g']==2),0)
        assert np.array_equal(v0,ss['K']) and all(a==0 for a in ss['B'])
        for j,r in enumerate(rr):
            codes={a:cr[j] for a,cr in ss.items()};z=out[r][None]['z']
            if held:
                for a,w in adopt['kept'].items():codes[a+'_kept']=codes[a+str(LAST) if a==w else w]
            def get(a):return 'early' if a=='K' and codes[a]!=0 or a in [a0+'_kept' for a0 in AR if adopt['kept'][a0]=='K'] and codes[a]!=0 else dec(codes[a])
            stat={}
            for a,c in codes.items():
                trace=out[r][get(a)];y=trace['z'];stat[a]=tally(z,y,target(c));S[near+'/'+tier+'/'+a].update(stat[a])
            if not held:
                for a in points:points[a]+=stat[a+str(LAST) if a in AR else a]['net']
                for a in AR:
                    for k0 in ('B','K',a+str(LAST)):pay(a,r,get(k0))
            else:
                assert set(out[r])-{None,'early'}==set(range(4))-{k[j]}
                possible=[b for b in range(4) if b!=k[j] and np.any(TAB[z,out[r][b]['z']]>0)]
                g0=target(codes['K']);earlier=int(stat['K']['rescue'])
                S['held/available/'+tier].update(n=1,rescuable=bool(possible),earlier=earlier,lost_early=bool(earlier and not any(TAB[z,out[r][b]['z'],g0-1]>0 for b in possible)))
                for a,b in [('AS','AO'),('AH','AS'),('AH','AO'),('US','UO'),('UH','US'),('AH','UH')]:
                    for suffix in (str(LAST),'_kept'):
                        ca,cb=a+suffix,b+suffix;ta,tb=out[r][get(ca)],out[r][get(cb)];d=stat[ca]['net']-stat[cb]['net']
                        actual=tuple(x[2] for x in ta['tr'])!=tuple(x[2] for x in tb['tr'])
                        S['held/pair/'+tier+'/'+a+'-'+b+'/'+suffix].update(n=1,proposal=codes[ca]!=codes[cb],physical=actual,better=d>0,worse=d<0,same=d==0,net=d,both=stat[ca]['both']-stat[cb]['both'])
                        if arr[r]['now'][8]==3 and suffix==str(LAST):
                            S['held/viable/'+tier+'/'+a+'-'+b].update(n=1,physical=actual,better=d>0,worse=d<0,same=d==0,net=d,both=stat[ca]['both']-stat[cb]['both'])
                        if suffix==str(LAST) and actual and a=='AH' and b=='AS' and d:
                            key='actual_H-S_'+tier+('_better' if d>0 else '_worse')
                            if key not in examples:examples[key]=dict(root=int(r),ref=z,observation=arr[r],H_code=int(codes[ca]),S_code=int(codes[cb]),H_y=ta['z'],S_y=tb['z'],delta=d)
    assert points==adopt['scores'] and {a:max(('K','B',a),key=points.get) for a in AR}==end['keep']==adopt['kept']
    assert all(bids[a]==end['bill'][a] for a in AR)
    for tier in ('near','tight'):
        bk=banks['held_'+tier];rr=bk['rr'];k=bk['k'];x,h,p0=bk['X'],bk['hi'],bk['p0']
        tab={a:model(snaps[LAST][a],x,h,p0,a[1]) for a in AR};rawU=np.zeros((len(rr),9),int)
        common=[defaultdict(list),defaultdict(list)];before={};yy=[];ids=[];yokes=[]
        for j,r in enumerate(rr):
            z=out[r][None]['z'];y=np.array([out[r][None if b==k[j] else b]['z'] for b in range(4)]);q=arr[r];nom=k[j]
            cond=(int(nom),z);common[0][cond].append(j);common[1][(*cond,*q['open'])].append(j)
            rep=tuple(x[j,:26])
            donor=before.get(rep)
            if donor is not None and not np.array_equal(x[j,26:],x[donor,26:]):
                xx=x[j].copy();xx[26:]=x[donor,26:];yokes.append(xx);ids.append(j);yy.append(donor)
            before[rep]=j
            rawU[j,1:]=TAB[z,y].reshape(8)
            for a,(pz,rho,d) in tab.items():
                s=S['cal/'+tier+'/'+a];s.update(n=1,base_nll=-float(np.log(max(pz[j,z],1e-12))))
                # Hindsight only: would a known reference terminal solve the choice problem?
                yyh=(d[j,:,z]@TAB[z,ys[z]])*rho[j,:,z,None];vv=np.r_[0.,yyh.reshape(8)];vv[1+2*nom:3+2*nom]=-np.inf
                true_ref_code=int(vv.argmax());normal_code=seal['held_'+tier]['plans'][a+str(LAST)][j]
                S['diagnostic/true_ref/'+tier+'/'+a].update(n=1,different=int(true_ref_code!=normal_code),with_ref=int(rawU[j,true_ref_code]),without=int(rawU[j,normal_code]))
                for b in range(4):
                    if b==nom:continue
                    change=z!=y[b];rv=rho[j,b,z]
                    s.update(ncomp=1,change=int(change),freq_nll=-float(np.log(max(rv if change else 1-rv,1e-12))))
                    if change:s.update(direction_nll=-float(np.log(max(d[j,b,z,np.nonzero(ys[z]==y[b])[0][0]],1e-12))))
        for name,pair in zip(('topic','exact_opening'),common):
            for key,jj in pair.items():
                b0,z=key[:2]
                for p,q in zip(jj[::2],jj[1::2]):
                    S['reversal/'+tier+'/'+name].update(pairs=1)
                    for b in range(4):
                        if b==b0:continue
                        for g in range(2):
                            if z&(1<<g):continue
                            v0=rawU[p,1+2*b+g];v1=rawU[q,1+2*b+g]
                            if v0*v1>=0:continue
                            S['reversal/'+tier+'/'+name].update(opposite=1)
                            for a,(_0,_1,d) in tab.items():
                                a1=float(d[p,b,z]@TAB[z,ys[z],g]);a2=float(d[q,b,z]@TAB[z,ys[z],g])
                                if name=='exact_opening' and a.endswith('O'):close(a1,a2)
                                S['reversal/'+tier+'/'+name].update({a+'_rank':int(abs(a1-a2)>1e-6 and (a1-a2)*(v0-v1)>0),a+'_both':int(a1*v0>1e-6 and a2*v1>1e-6)})
                            ex='opposition_'+tier+'_'+name
                            H=tab['AH'][2]
                            if ex not in examples and (H[p,b,z]@TAB[z,ys[z],g])*v0>0 and (H[q,b,z]@TAB[z,ys[z],g])*v1>0:
                                examples[ex]=dict(roots=[int(rr[p]),int(rr[q])],same_base=z,nominal=b0,b=b,goal=1<<g,reached=[arr[rr[p]],arr[rr[q]]],outcomes=[out[rr[p]][b]['z'],out[rr[q]][b]['z']])
        for mode,width in [('O',15),('S',26),('H',42)]:
            by=defaultdict(list)
            for j in range(len(rr)):by[tuple(x[j,:width])].append(j)
            for u in by.values():
                v=rawU[u];at=float(v.max(1).sum());bucket=float(v.sum(0).max());S['alias/'+tier+'/'+mode].update(groups=1,cases=len(u),retrospective=at,consistent=bucket,unalias=at-bucket)
        if ids:
            jx=np.array(ids);o0=full_policy(tab['AH'],k)[jx];swap_input=np.stack(yokes)
            for a in ('AH','UH'):
                now=full_policy(tab[a],k)[jx];borrow=full_policy(model(snaps[LAST][a],swap_input,h[jx],p0[jx],'H'),k[jx])
                for j,cc,bb,donor in zip(jx,now,borrow,yy):
                    r=rr[j];l=out[r][dec(cc)];s=out[r][dec(bb)]
                    n0=rawU[j,cc];n1=rawU[j,bb];d=int(n0-n1)
                    S['yoke/'+tier+'/'+a].update(n=1,diff=int(cc!=bb),better=d>0,worse=d<0,same=d==0,net=d,physical=int([x[2] for x in l['tr']]!=[x[2] for x in s['tr']]))
    assert sum((s for a,s in S.items() if a.startswith('physical/')),Counter())==end['cost']
    return dict(i=i,world=origin['world'],keep=end['keep'],cost=end['cost'],bill=bids,stats=S,examples=examples)
def main():
    rec=rd(R/'exit.json');assert rec['complete'] and all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in rd(R/'start.json')['pins'].items())
    with ProcessPoolExecutor(max_workers=C['workers']) as pp:rows=list(pp.map(analysis,C['sources']))
    S=defaultdict(Counter);bill=defaultdict(Counter)
    for r in rows:
        for k,d in r['stats'].items():S[k].update(d)
        for k,d in r['bill'].items():bill[k].update(d)
    assert sum((Counter(r['cost']) for r in rows),Counter())==rec['cost']
    with (E/'comparison.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);cols=('n','sent','rescue','harm','net','both','timely','intact');w.writerow(['tier','stage','arm',*cols])
        for phase in ('near','tight','combined'):
            for stage in (*C['stages'],'retained'):
                for a in (AR if stage!='retained' else ['B','K',*AR]):
                    code=a+str(stage) if stage!='retained' else a if a in ('B','K') else a+'_kept';p=Counter()
                    for tier in ('near','tight') if phase=='combined' else (phase,):p.update(S['held/'+tier+'/'+code])
                    w.writerow([phase,stage,a,*[p[z] for z in cols]])
    save(E/'results.json',dict(native=rec,bill=bill,pooled=S,sources=rows));print('read-only check',rec['cost'],dict(S['audit']),flush=True)
if __name__=='__main__':main()
