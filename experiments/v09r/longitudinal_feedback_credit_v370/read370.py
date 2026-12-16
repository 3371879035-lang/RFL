"""Independent archive replay. Check public inputs, pre-action forecasts, actual paths, unique experience and whole retention."""
from arena370 import *
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from scipy.special import softmax,expit,logsumexp,xlogy
import json,read366 as audit
O=R/'report'
Cmat=np.array([[1/np.sqrt(6),-1/np.sqrt(2)],[-2/np.sqrt(6),0.],[1/np.sqrt(6),1/np.sqrt(2)]])
def forecast(f,l,t):
    k=int(t[0,0]);d=f@t[1:]
    if k<=1:return softmax(l+(d@Cmat.T if k else 0),axis=1)
    o=logsumexp(l[:,[0,2]],axis=1)-l[:,1]+np.sqrt(1.5)*d[:,0];q=expit(l[:,2]-l[:,0]+np.sqrt(2)*d[:,1]);r=expit(o);return np.column_stack((r*(1-q),1-r,r*q))
def gradient(data,t):
    f,l,y,w=[data[q] for q in ('f','l','y','w')];p=forecast(f,l,t)
    if int(t[0,0])==1:
        err=p-np.eye(3)[y];g=f.T@((err@Cmat)*w[:,None])
    else:
        r=p[:,0]+p[:,2];q=p[:,2]/r;v=y!=1
        err=np.column_stack((np.sqrt(1.5)*(r-v.astype(int)),np.sqrt(2)*v*(q-(y==2).astype(int))))
        g=f.T@(err*w[:,None])
    return float(abs(g+2*t[1:]).max())
def info(p):
    qm=p.mean(1);j=np.maximum(0.,np.sum(p*(np.log(p)-np.log(qm[:,None,:])),axis=(1,2))/3)
    nz=p[:,:,[0,2]].sum(2);r=nz.mean(1);cond=p[:,:,[0,2]]/nz[:,:,None];mean=qm[:,[0,2]]/r[:,None]
    d=np.maximum(0.,np.sum(nz[:,:,None]*cond*(np.log(cond)-np.log(mean[:,None,:])),axis=(1,2))/3)
    assert np.all(d<=j+1.e-12);return j,d
def near(a,b):np.testing.assert_allclose(a,b,rtol=2.e-7,atol=2.e-10)
def public(bl,r,ph,b,i,H,s,sn,pn):
    js,idx,off,phi,q,m0=audit.independent_book(r,bl);mem=B.state(i,0);pre=m0+phi@mem.theta;audit.near(r['pre'],pre)
    x=audit.desc(r,bl,js,q,pre,np.sqrt(np.maximum(0.,(phi*(phi@mem.P)).sum(1))))
    h0=s['phi'];beta=phi@np.linalg.solve(np.linalg.inv(mem.P)+h0.T@h0,h0.T);_,vv=audit.alts(sn,s['x'],x,pre,beta,s['u'],s['e']);audit.near(vv,r['full'])
    hn,ln=audit.neural(B.design(x,pre,np.array(r['full'])).astype(float),pn);z=rd(R/f'{i}_{b}_{ph}_frame.npz');audit.near(z['h'],hn);audit.near(z['l'],ln)
    orig=pre>0;go=np.array(bl['goal'])[js];ok=orig==(np.array(r['full'])>0)
    for key,val in [('orig',orig),('ok',ok),('goal',go),('root',r['ids'])]:assert np.array_equal(val,z[key])
    h=z['h'];f=np.column_stack((np.ones(len(h)),(h[:,1:]-H['center'])/H['radius']))
    bl.update(roots=r['ids'],ix=idx,offer=off,go=go,Z=orig,ok=ok,feat=f,base={k:z['l']+h@H[k][0] for k in K})
def sumrow(bl,p,k,m,probs,j):
    v=audit.perf(p,m,j);v['net']=v.pop('vsG');ix=np.flatnonzero(bl['ok']);u=p['u'][ix]
    y=1+(1-2*bl['Z'][ix].astype(int))*u;z=probs[:,j];nz=z[:,0]+z[:,2];has=y!=1;sg=z[:,2]/nz
    full=-np.log(z[np.arange(len(y)),y]).sum();o=-np.log(np.where(has,nz,z[:,1])).sum();sign=-np.log(np.where(y==2,sg,1-sg)[has]).sum()
    assert abs(o+sign-full)<1.e-7
    return dict(eligible=len(y),informative=int(has.sum()),correct_sign=int(((sg[has]>.5)==(y[has]==2)).sum()),full_nll=float(full),occ_nll=float(o),sign_nll=float(sign),**v)
def one(i,upto=None):
    B.setup_cpu();sn=audit.weights(B.prev359.R/f'{i}_scope.pt');pn=audit.weights(B.prev361.R/f'{i}_prior.pt');H=rd(prev.LAST/f'{i}_0_weights.npz');s=rd(HIST/f'{i}_0_support.npz');_,xx=prev.original(i,0)
    waves=read(R/'exit.json')['waves'] if upto is None else upto;I=np.zeros((34,2));keys=[(k,m) for k in K for m in METHOD];base_data={};data={};rows=defaultdict(list);cost=Counter()
    for k,d in xx.items():
        f=np.column_stack((np.ones(len(d['h'])),(d['h'][:,1:]-H['center'])/H['radius']));base_data[k]=dict(f=f,l=d['l']+d['h']@H[k][0],y=1+(1-2*d['orig'].astype(int))*d['u'],w=d['w'],root=d['roots'])
        for m in METHOD:data[k,m]=base_data[k]
    prevstate=rd(R/f'{i}_-1_ready.npz')
    for k,m in keys:
        for z in ('portfolio','joint','factor','wave','reset'):assert np.array_equal(prevstate[k+'_'+m+'_'+z],I)
        for z in ['newJ','newF','newW']:assert gradient(data[k,m],prevstate[k+'_'+m+'_'+z])<5.e-5
    for b in range(waves+int(upto is None)):
        final=b==waves;z=rd(R/f"{i}_{b}_{'final' if final else 'entry'}.npz");assert all(np.array_equal(v,prevstate[key]) for key,v in z.items())
        entry=z;priorwave=rd(R/f'{i}_{b-1}_entry.npz') if b>0 else None
        street=['blind'] if final else ['field','ask','trial'];phix=0;bl=None;cc=Counter();oldtrial=None
        with gzip.open(R/f"{i}_{b}_{'final' if final else 'training'}.jsonl.gz",'rt',encoding='utf8') as stream:
            for line in stream:
                r=json.loads(line);ev=r['ev']
                if ev in ('start','final_start'):
                    assert r['i']==i and r['bout']==b
                    if not final:assert r['n']=={k+'/'+m:len(data[k,m]['y']) for k,m in keys}
                elif ev=='open':
                    ph=street[phix];assert bl is None and r['ph']==ph;ids=r['ids'];n=C['phases'][ph]//6
                    assert ids==[C['starts'][ph]+side*C['side']+zone*C['stride']+b*n+j for j in range(n) for zone in range(3) for side in (0,1)]
                    bl=dict(r,index={v:j for j,v in enumerate(ids)},paths=defaultdict(dict),sealed=False)
                elif ev=='arrive':assert r['ph']==ph and r['ids']==bl['ids'];bl['arrival']=r
                elif ev=='pre':
                    assert r['ph']==ph and r['bout']==b and not bl['paths'];public(bl,r,ph,b,i,H,s,sn,pn);F=bl['feat'];ix=np.flatnonzero(bl['ok'])
                    if ph=='ask':
                        slots={k:ballots(bl,i,b,k) for k in K};rc={key:dict(js=[],y=[],w=[],cost=0,dispute=0,conseq=0,nz=0,ig=0.,direction_ig=0.,same_random=0,pre_full_nll=0.,pre_sign_nll=0.) for key in keys};asked=set();t=0;allowed=None
                    else:
                        got=rd(R/f'{i}_{b}_{ph}_predict.npz');M={}
                        for k in K:
                            base=bl['base'][k];ps=[forecast(F,base,I)]+[forecast(F,base,z[k+'_'+m+'_'+name]) for m in METHOD for name in TYPES]
                            stack=np.stack(ps,axis=1);near(stack[ix],got[k]);M[k]=bl['Z'][:,None]^(bl['ok'][:,None]&(stack[:,:,2]>stack[:,:,0]))
                        bl['M']=M
                elif ev=='ordinary_seal':assert r['ph']==ph and not bl['paths'];bl['sealed']=True
                elif ev=='scope':assert bl['sealed'] and r['pair']==ix.tolist();bl['mask']=bl['ok']
                elif ev=='predict':
                    assert ph=='ask' and t==r['t'] and allowed is None;chosen={};shown=r['shown'];scratch={}
                    for k,m in keys:
                        boxes,coins=slots[k];box=boxes[t];base=bl['base'][k];qprefix=k+'_'+m+'_'
                        p=np.stack([forecast(F[box],base[box],z[qprefix+n]) for n in ('portfolio','newJ','newF')],axis=1)
                        ig,di=info(p);q=np.full(len(box),1/len(box));v=di if m=='direction_info' else ig
                        if m!='uniform' and v.sum()>1.e-13:q=.5*q+.5*v/v.sum()
                        idx=min(len(box)-1,int(np.searchsorted(np.cumsum(q),coins[t],'right')));j=int(box[idx]);s0=shown[k+'/'+m]
                        assert (j,bl['roots'][j],len(box),coins[t])==(s0['j'],s0['root'],s0['size'],s0['coin']);near(q[idx],s0['q']);near(p[idx],s0['expert']);near(ig[idx],s0['joint']);near(di[idx],s0['direction'])
                        chosen[k,m]=j;scratch[k,m]=p[idx]
                    new=set(chosen.values())-asked;allowed={bl['roots'][j] for j in new}
                elif ev=='path':
                    assert r['ph']==ph and ((ph=='ask' and allowed is not None and r['r'] in allowed) or (ph!='ask' and bl['sealed'] and 'mask' in bl))
                    audit.checked_path(bl,r);cc['episodes']+=1;cc['steps']+=len(r['tr'])
                elif ev=='answer':
                    assert ph=='ask' and r['t']==t and new==set(r['fresh']);asked.update(new)
                    for k,m in keys:
                        key=k,m;j=chosen[key];u,n0,n1,z0,z1=audit.fact(bl,j);y=1+(1-2*int(bl['Z'][j]))*u
                        ans=r['receipt'][k+'/'+m];assert ans==dict(j=j,raw0=z0,raw1=z1,y=y,plus=n0+n1-1);ss=shown[k+'/'+m]
                        rr=rc[key];assert j not in rr['js'];rr['js'].append(j);rr['y'].append(y);rr['w'].append(1/(ss['size']*ss['q']));rr['cost']+=ans['plus']
                        experts=scratch[key];p=experts[0];d=experts[:,2]>experts[:,0];dis=int(d[0]!=d[1] or d[0]!=d[2])
                        rr['dispute']+=dis;rr['conseq']+=dis*int(u!=0);rr['nz']+=int(u!=0);rr['ig']+=ss['joint'];rr['direction_ig']+=ss['direction'];rr['same_random']+=int(j==chosen[k,'uniform'])
                        rr['pre_full_nll']-=np.log(p[y])
                        if u!=0:rr['pre_sign_nll']-=np.log(p[y]/(p[0]+p[2]))
                    t+=1;allowed=None
                elif ev=='learn':
                    assert ph=='ask' and t==r['completed'] and t in (32,64);nm='mid' if t==32 else 'proposed';current=rd(R/f'{i}_{b}_{nm}.npz')
                    for k,m in keys:
                        rr=rc[k,m];j=rr['js'];d=dict(root=np.array(bl['roots'])[j],f=F[j],l=bl['base'][k][j],y=np.array(rr['y']),w=np.array(rr['w']));newdata=extend(data[k,m],d);prefix=k+'_'+m+'_'
                        for typ in ('portfolio','joint','factor','wave','reset')+(('newW',) if t==32 else ()):assert np.array_equal(z[prefix+typ],current[prefix+typ])
                        stat=r['stats'][k+'/'+m];assert len(newdata['root'])==len(np.unique(newdata['root']))==stat['total']==36+64*b+t
                        tests=[('joint','newJ',newdata),('factor','newF',newdata)]
                        if t==64:
                            tests.append(('wave_only','newW',extend(base_data[k],d)));data[k,m]=newdata
                            archived=rd(R/f'{i}_{b}_{k}_{m}_paid.npz')
                            for col,val in d.items():
                                if col in ('root','y'):assert np.array_equal(archived[col],val)
                                else:near(archived[col],val)
                        for name,typ,dd in tests:
                            actual=gradient(dd,current[prefix+typ]);g=stat[name]['maxgrad']
                            assert abs(actual-g)<2e-7 and np.isfinite(actual)
                            rows['fits'].append(dict(source=i,bout=b,k=k,method=m,at=t,scope=typ,n=len(dd['y']),gradient=g,converged=stat[name]['converged'],iterations=stat[name]['iterations']))
                        if t==64:rows['inquiries'].append(dict(source=i,bout=b,k=k,method=m,n=t,**{k0:v for k0,v in rr.items() if k0 not in ('js','y','w')}))
                    z=current
                    if t==64:
                        assert set(bl['paths'])=={bl['roots'][j] for j in asked};cc['unique_inquiry_pairs']+=len(asked);cc['prefix_only_steps']+=len(bl['ids'])-len(asked);bl=None;phix+=1
                elif ev=='ordinary_end':
                    assert bl['sealed'] and r['ph']==ph;p=audit.panel(bl);cc['prefix_only_steps']+=p['extra_prefix'];sc={}
                    for k,m in M.items():
                        sc[k]=audit.delta(m,m[:,0],p['u'],p['mask']).tolist();metrics=[]
                        for j,nm in enumerate(LABEL):
                            v=sumrow(bl,p,k,m,got[k],j);metrics.append(v)
                            rows['policies'].append(dict(source=i,bout=b,k=k,phase=ph,name=nm,**v))
                        previous=entry if ph=='trial' else priorwave
                        if previous is not None:
                            for how in METHOD:
                                prefix=k+'_'+how+'_';ll=bl['base'][k][ix];ff=bl['feat'][ix];orig=bl['Z'][ix]
                                anchors=[forecast(ff,ll,I)]+[forecast(ff,ll,previous[prefix+head]) for head in ('portfolio','newJ','newF')]
                                oldactions=np.stack([orig^(v[:,2]>v[:,0]) for v in anchors],1)
                                unanimous=(oldactions==oldactions[:,[0]]).all(1)
                                for nm in ('portfolio','newJ','newF','newW'):
                                    now=m[ix,LABEL.index(how+'/'+nm)]
                                    dd=now.astype(int)-oldactions[:,1].astype(int);v=dd*p['u'][ix]
                                    new=unanimous&(dd!=0)
                                    rows['transfer'].append(dict(source=i,bout=b,k=k,phase=ph,method=how,head=nm,changed=int(np.count_nonzero(dd)),better=int((v>0).sum()),worse=int((v<0).sum()),vs_old_port=int(v.sum()),
                                      novel=int(new.sum()),novel_better=int((v[new]>0).sum()),novel_worse=int((v[new]<0).sum()),novel_net=int(v[new].sum())))
                        for a0,b0 in [('direction_info/portfolio','I'),('direction_info/factor','direction_info/joint'),('direction_info/factor','direction_info/wave'),('direction_info/factor','direction_info/reset'),
                                      ('direction_info/newF','direction_info/newJ'),('direction_info/newF','direction_info/newW'),('direction_info/portfolio','uniform/portfolio'),
                                      ('direction_info/portfolio','joint_info/portfolio'),('direction_info/factor','uniform/factor'),('uniform/factor','uniform/joint'),('uniform/factor','uniform/reset')]:
                            aidx,bidx=LABEL.index(a0),LABEL.index(b0);dd=m[:,aidx].astype(int)-m[:,bidx].astype(int);diff=dd!=0;assert np.all(p['mask'][diff])
                            val=dd[diff]*p['u'][diff];a1,b1=metrics[aidx],metrics[bidx]
                            rows['comparisons'].append(dict(source=i,bout=b,k=k,phase=ph,comparison=a0+' vs '+b0,changed=int(diff.sum()),better=int((val>0).sum()),worse=int((val<0).sum()),net=int(val.sum()),
                              eligible=a1['eligible'],informative=a1['informative'],full_loss_delta=a1['full_nll']-b1['full_nll'],sign_loss_delta=a1['sign_nll']-b1['sign_nll']))
                    assert sc==r['scores']
                    if ph=='trial':oldtrial=sc
                    bl=None;phix+=1
                elif ev=='retain':
                    assert not final and bl is None and oldtrial is not None;ret=rd(R/f'{i}_{b}_retained.npz')
                    for k,m in keys:
                        def ix0(a):return 0 if a=='I' else LABEL.index(m+'/'+a)
                        opts=dict(portfolio=['portfolio','newJ','newF'],joint=['joint','newJ'],factor=['factor','newF'],wave=['wave','newW'],reset=['I','newW'])
                        prefix=k+'_'+m+'_';scores=oldtrial[k]
                        for n,options in opts.items():
                            win=max(options,key=lambda q:scores[ix0(q)]);assert r['choice'][k+'/'+m][n]==win
                            expect=I if win=='I' else z[prefix+win];assert np.array_equal(ret[prefix+n],expect)
                            rows['adoptions'].append(dict(source=i,bout=b,k=k,method=m,arm=n,choice=win,took=int(win!=options[0]),old=scores[ix0(options[0])],new=scores[ix0(win)],gain=scores[ix0(win)]-scores[ix0(options[0])]))
                        for n in ('newJ','newF','newW'):assert np.array_equal(ret[prefix+n],z[prefix+n])
                    prevstate=ret
                elif ev=='end':
                    assert phix==len(street) and bl is None;cc['physical_steps']=cc['steps']+cc['prefix_only_steps'];assert dict(cc)==r['cost'];cost.update(cc)
                else:raise ValueError(ev)
    return rows,cost
def write(name,rows):
    with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    ex=read(R/'exit.json');assert ex['complete'];O.mkdir();st=time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as pool:out=list(pool.map(one,C['sources']))
    cc=Counter()
    for _,c in out:cc.update(c)
    assert cc==Counter(ex['training_cost'])+Counter(ex['final_cost'])
    for key in out[0][0]:write(key,[r for rs,_ in out for r in rs[key]])
    save(O/'account.json',dict(complete=True,waves=ex['waves'],sources=8,cost=cc,seconds=time.monotonic()-st))
if __name__=='__main__':main()
