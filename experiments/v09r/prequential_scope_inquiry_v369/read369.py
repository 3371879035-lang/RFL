"""Replay the predictive commitments, their own terminal feedback, and every adoption. No environment calls."""
from arena369 import *
import read366 as audit
from scipy.special import logsumexp,expit
from collections import defaultdict
import json
O=R/'report';groups=np.repeat(np.arange(97),[3]+[6]*96);counts=np.bincount(groups)
base=np.r_[.5,np.full(96,.5/96)]
def posterior(L,mem):
    cold=L+np.log(base[groups]/counts[groups]);shared=L+mem[:-1][groups]-np.log(counts[groups])
    joint=np.logaddexp(cold+np.log(expit(-mem[-1])),shared+np.log(expit(mem[-1])))
    w=softmax(joint);c=softmax(cold);s=softmax(shared);od=mem[-1]+logsumexp(shared)-logsumexp(cold)
    probs=np.bincount(groups,weights=s);return w,c,softmax(L[:3]),np.r_[np.log(probs),od]
def checkframe(r,bl,i,b,ph,support,sn,pn,H,th):
    js,idx,off,phi,q,m0=audit.independent_book(r,bl);mm=B.state(i,prior.old.C['origins'][b]);m=m0+phi@mm.theta;audit.near(r['pre'],m)
    ds=audit.desc(r,bl,js,q,m,np.sqrt(np.maximum(0.,(phi*(phi@mm.P)).sum(1))))
    hx=support['phi'];beta=phi@np.linalg.solve(np.linalg.inv(mm.P)+hx.T@hx,hx.T)
    _,full=audit.alts(sn,support['x'],ds,m,beta,support['u'],support['e']);audit.near(r['full'],full)
    h,l=audit.neural(B.design(ds,m,np.array(r['full'])).astype(float),pn);z=rd(R/f'{i}_{b}_{ph}_frame.npz');audit.near(z['h'],h);audit.near(z['l'],l)
    go=np.array(bl['goal'])[js];Z=m>0;ok=Z==(np.array(r['full'])>0)
    for k,v in [('goal',go),('orig',Z),('ok',ok),('root',r['ids'])]:assert np.array_equal(v,z[k])
    h,l=z['h'],z['l'];F=np.column_stack([np.ones(len(h)),(h[:,1:]-H['center'])/H['radius']])
    bit=(h[:,1:,None]>th).reshape(len(h),-1);a=np.column_stack([np.full(len(h),j) for j in range(3)]+[np.where(bit[:,j],right,left) for j in range(96) for left in range(3) for right in range(3) if left!=right]).astype('uint8')
    e={k:np.stack([softmax(l+h@H[k][j],axis=1) for j in (0,3,2)],axis=1) for k in K}
    bl.update(roots=r['ids'],ix=idx,offer=off,go=go,Z=Z,ok=ok,orig=Z,goal=go,h=h,l=l,features=F,assign=a,experts=e)
def mix(a,expert,w):
    mass=np.array([np.sum((a==j)*w,axis=1) for j in range(3)]).T
    return np.sum(mass[:,:,None]*expert,axis=1),mass
def number(row):
    return np.sqrt(np.sum(row*row))
def stationary(h,offset,delta,y,w):
    p=softmax(offset+h@delta,axis=1);p[np.arange(len(y)),y]-=1
    return float(abs(h.T@(p*w[:,None])+2.*delta).max())
def held_predictions(bl,k,book):
    e=bl['experts'][k];a=bl['assign'];f=bl['features'];seq=[*e.transpose(1,0,2),e.mean(axis=1)]
    for m in METHOD:
        state=book[k,m]
        for typ in TYPES:
            par=state[typ]
            if typ=='residual48':p=softmax(np.log(mix(a,e,state['post24'])[0])+f@par,axis=1)
            elif typ=='refit48':p=softmax(bl['l']+bl['h']@par,axis=1)
            elif typ=='flat48':p=np.sum(e*par[None,:,None],axis=1)
            else:p=mix(a,e,par)[0]
            seq.append(p)
    return np.stack(seq,axis=1)
def verify(i):
    B.setup_cpu();sn=audit.weights(B.prev359.R/f'{i}_scope.pt');pn=audit.weights(B.prev361.R/f'{i}_prior.pt')
    store={};badstore={};rows=defaultdict(list);cost=defaultdict(Counter);b=0;ph='ask';bl=None;seen=set();keys=[(k,m) for k in K for m in METHOD]
    for key in keys:store[key]=np.r_[np.log(base),0.];badstore[key]=store[key].copy()
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);ev=r['ev']
            if ev=='origin':assert r['i']==i and r['seed']==C['seed']+i
            elif ev=='open':
                assert bl is None and r['ph']==ph
                if ph=='ask':
                    H=rd(LAST/f'{i}_{b}_weights.npz');th,oldrows=original(i,b);support=rd(HIST/f'{i}_{b}_support.npz')
                    st={key:dict(L=np.zeros(579),bad=np.zeros(579),js=[],u=[],wt=[],cost=0,n640=0,snap={}) for key in keys};t=0;asked=set();allow=None;kept=portfolio=None;fits={}
                    for k,m in keys:st[k,m]['snap']['step640']=posterior(st[k,m]['L'],store[k,m])[0]
                ids=r['ids'];n=C['phases'][ph]//6;assert ids==[C['starts'][ph]+side*100000+z*C['stride']+b*n+j for j in range(n) for z in range(3) for side in (0,1)] and not seen.intersection(ids);seen.update(ids)
                bl=dict(r,index={v:j for j,v in enumerate(ids)},paths=defaultdict(dict),sealed=False);cost[ph]['screens']+=len(ids)
            elif ev=='arrive':assert r['ids']==bl['ids'] and r['ph']==ph;bl['arrival']=r
            elif ev=='pre':
                assert r['ph']==ph and r['bout']==b and not bl['paths'];checkframe(r,bl,i,b,ph,support,sn,pn,H,th)
                if ph=='ask':book={k:ballot(bl,i,b,k) for k in K}
                else:
                    got=rd(R/f'{i}_{b}_{ph}_pred.npz');probs={k:held_predictions(bl,k,fits) for k in K}
                    for k in K:np.testing.assert_allclose(probs[k],got[k],rtol=1e-10,atol=1e-12)
                    M={k:bl['Z'][:,None]^(bl['ok'][:,None]&(v[:,:,2]>v[:,:,0])) for k,v in got.items()};bl['M']=M
            elif ev=='predict':
                assert ph=='ask' and t==r['t'] and allow is None
                shown=r['shown'];chosen={};before={};a=bl['assign']
                for k,m in keys:
                    state=st[k,m];boxes,coins,wrong=book[k];ix=boxes[t];expert=bl['experts'][k];w=posterior(state['L'],store[k,m])[0]
                    pred,g=mix(a[ix],expert[ix],w);g0=np.full_like(g,1/3) if m=='static' else g
                    qq=(g0[:,:,None]*expert[ix]).sum(1)
                    ig=np.maximum(0.,(g0[:,:,None]*expert[ix]*(np.log(expert[ix])-np.log(qq[:,None,:]))).sum((1,2)));q=np.full(len(ix),1./len(ix))
                    if m!='random' and ig.sum()>1.e-13:q=(q+ig/ig.sum())*.5
                    jj=min(len(ix)-1,int(np.searchsorted(np.cumsum(q),coins[t],'right')));j=int(ix[jj]);row=shown[k+'/'+m]
                    assert (row['root'],row['j'],row['wr'],row['coin'],row['size'])==(bl['roots'][j],j,int(wrong[j]),coins[t],len(ix)) and np.isclose(q[jj],row['q'],rtol=1e-9,atol=1e-11)
                    for name,v in [('belief',g[jj]),('pred',pred[jj]),('experts',expert[j])]:np.testing.assert_allclose(row[name],v,rtol=1e-10,atol=1e-12)
                    chosen[k,m]=j;before[k,m]=w
                new=set(chosen.values())-asked;allow={bl['roots'][j] for j in new}
            elif ev=='path':
                assert r['ph']==ph and ((ph=='ask' and allow is not None and r['r'] in allow) or (ph!='ask' and bl['sealed'] and 'mask' in bl))
                audit.checked_path(bl,r);cost[ph].update(completed=1,episode_steps=len(r['tr']))
            elif ev=='received':
                assert r['t']==t and set(r['fresh'])==new;asked.update(new)
                for k,m in keys:
                    key=k,m;j=chosen[key];z=shown[k+'/'+m];state=st[key]
                    u,n0,n1,z0,z1=audit.fact(bl,j);plus=n0+n1-1;y=(1-2*int(bl['Z'][j]))*u+1
                    state['cost']+=plus;assert r['after'][k+'/'+m]==dict(j=j,y=y,u=u,z0=z0,z1=z1,plus=plus,cost=state['cost'])
                    assert j not in state['js'];state['js'].append(j);state['u'].append(u);state['wt'].append(1/(z['q']*z['size']))
                    e=bl['experts'][k][j];ell=np.log(e[:,y]);state['L']+=ell[a[j]];state['bad']+=ell[a[z['wr']]]
                    w=posterior(state['L'],store[key])[0]
                    after,gw=mix(a[[j]],e[None],w);bef=np.array(z['belief']);diff=(e[:,2]>e[:,0]);gain=np.log(after[0,y])-np.log(z['pred'][y])
                    rows['inquiries'].append(dict(source=i,bout=b,k=k,method=m,t=t+1,root=z['root'],wrong_root=bl['roots'][z['wr']],q=z['q'],size=z['size'],real_y=y,no_request=z0,request=z1,
                        signed=u,ig=z['ig'],proper_before=-np.log(z['pred'][y]),pI=e[0,y],pB=e[1,y],pC=e[2,y],beliefI=bef[0],beliefB=bef[1],beliefC=bef[2],afterI=gw[0,0],afterB=gw[0,1],afterC=gw[0,2],
                        top_change=int(bef.argmax()!=gw[0].argmax()),diffBC=int(diff[1]!=diff[2]),dispute=int(np.any(diff!=diff[0])),meaningful=int(np.any(diff!=diff[0]) and u!=0),
                        gain_on_own=float(gain),plus=plus,same_random=int(j==chosen[k,'random']),same_static=int(j==chosen[k,'static'])))
                    if t+1 in (12,24,48):state['snap']['post'+str(t+1)]=w
                    if state['cost']<=640:state['snap']['step640']=w;state['n640']=t+1
                t+=1;allow=None
            elif ev=='freeze':
                assert ph=='ask' and t==48 and allow is None and set(bl['paths'])=={bl['roots'][j] for j in asked}
                saved=rd(R/f'{i}_{b}_states.npz');cost[ph].update(pairs=len(asked),prefix_only=len(bl['ids'])-len(asked))
                for k,m in keys:
                    key=k,m;pre=k+'_'+m+'_';state=st[key];snap=dict(state['snap']);w,c,flat,pnext=posterior(state['L'],store[key]);wrong,_,_,bnext=posterior(state['bad'],badstore[key])
                    snap.update(cold48=c,flat48=flat,wrong48=wrong)
                    for name,val in {**snap,'start':store[key],'end':pnext,'wrongstart':badstore[key],'wrongend':bnext}.items():np.testing.assert_allclose(saved[pre+name],val,rtol=1e-9,atol=1e-10)
                    v=r['summary'][k+'/'+m];assert v['n640']==state['n640'] and v['cost']==state['cost']
                    old=oldrows[k];j=np.array(state['js']);wt=np.array(state['wt']);u=np.array(state['u']);Z=bl['Z'];y=1+(1-2*Z[j].astype(int))*u;jj=j[24:]
                    rp=saved[pre+'residual48'];offset=np.log(mix(bl['assign'][jj],bl['experts'][k][jj],snap['post24'])[0])
                    assert stationary(bl['features'][jj],offset,rp,y[24:],wt[24:])<2e-5
                    wh=saved[pre+'refit48'];wi=H[k][0];dw=wh-wi;qcoef=np.vstack((dw[0]+H['center']@dw[1:],H['radius']*dw[1:]))
                    allh=np.vstack((old['h'],bl['h'][j]));alll=np.vstack((old['l'],bl['l'][j]));af=np.column_stack((np.ones(len(allh)),(allh[:,1:]-H['center'])/H['radius']))
                    ally=np.r_[1+(1-2*old['orig'].astype(int))*old['u'],y]
                    assert stationary(af,alll+allh@wi,qcoef,ally,np.r_[old['w'],wt])<2e-5
                    fits[key]={ty:saved[pre+ty] for ty in TYPES}
                    rows['learning'].append(dict(source=i,bout=b,k=k,method=m,added=48,n640=state['n640'],cost=state['cost'],step_spent=min(640,state['cost']),
                        share_before=float(expit(store[key][-1])),share_after=float(expit(pnext[-1])),global_mass=w[:3].sum(),strongest_structure=int(np.bincount(groups,weights=w).argmax()),residual_norm=number(rp)))
                    store[key]=pnext;badstore[key]=bnext
                bl=None;ph='trial'
            elif ev=='seal':assert ph in ('trial','blind') and r['ph']==ph and r['kept']==kept and r['portfolio']==portfolio and not bl['paths'];bl['sealed']=True
            elif ev=='scope':
                assert bl['sealed'] and not bl['paths'] and r['pair']==np.flatnonzero(bl['ok']).tolist();bl['mask']=bl['ok']
            elif ev=='finished':
                assert r['ph']==ph;p=audit.panel(bl);cost[ph]['prefix_only']+=p['extra_prefix'];sc={k:audit.delta(m,m[:,0],p['u'],p['mask']).tolist() for k,m in M.items()}
                assert sc==r['scores']
                if ph=='trial':
                    kept={k:[int(v>0) for v in a] for k,a in sc.items()};portfolio={}
                    for k in K:
                        portfolio[k]={}
                        for met in METHOD:
                            opts=[0]+[LABEL.index(met+'/'+ty) for ty in ('post48','residual48','refit48')]
                            portfolio[k][met]=int(opts[np.argmax(np.array(sc[k])[opts])])
                assert kept==r['kept'] and portfolio==r['portfolio']
                ix=np.flatnonzero(bl['ok']);y=1+(1-2*bl['Z'][ix].astype(int))*p['u'][ix]
                for k,m in M.items():
                    # Summaries only of genuinely paired eligible rows; raw task consequences use all ordinary roots.
                    met=[];preds=probs[k][ix];ds=m[ix,:3]!=m[ix,0,None];split=ds.any(1);globalvscontext=m[ix,1]!=m[ix,2]
                    for col,nm in enumerate(LABEL):
                        vv=preds[:,col];nll=-np.log(vv[np.arange(len(ix)),y]);brier=((vv-np.eye(3)[y])**2).sum(1);choice=m[:,col];delta=choice[ix].astype(int)-m[ix,0].astype(int)
                        outside=(~split)&(delta!=0);v=audit.perf(p,m,col);v['vsI']=v.pop('vsG')
                        met.append(dict(eligible=len(ix),nll=float(nll.sum()),brier=float(brier.sum()),p_sum=float(vv[np.arange(len(ix)),y].sum()),
                          b_c_dispute=int(globalvscontext.sum()),nll_dispute=float(nll[globalvscontext].sum()),informative=int((y!=1).sum()),direction_correct=int(((np.sign(vv[:,2]-vv[:,0])==y-1)&(y!=1)).sum()),
                          outside=int(outside.sum()),outside_net=int(delta[outside]@p['u'][ix][outside]),**v))
                    for c,nm in enumerate(LABEL):
                        for rule,j in [('raw',c)]+([('confirmed',c if kept[k][c] else 0)] if ph=='blind' else []):
                            rows['policies'].append(dict(source=i,bout=b,k=k,phase=ph,name=nm,rule=rule,chosen=LABEL[j],**met[j]))
                    for name,j in portfolio[k].items():rows['policies'].append(dict(source=i,bout=b,k=k,phase=ph,name=name+'/portfolio',rule='portfolio',chosen=LABEL[j],**met[j]))
                    if ph=='blind':
                        def contrast(name,left,right):
                            d=m[:,left].astype(int)-m[:,right].astype(int);changed=d!=0;assert not np.any(changed&~p['mask']);v=d[changed]*p['u'][changed]
                            rows['comparisons'].append(dict(source=i,bout=b,k=k,name=name,issued=LABEL[left],ref=LABEL[right],changed=int(changed.sum()),better=int((v>0).sum()),worse=int((v<0).sum()),net=int(v.sum()),nll_delta=met[left]['nll']-met[right]['nll'],eligible=len(ix)))
                        for one,two in [('adaptive/post48','random/post48'),('adaptive/post48','static/post48'),('adaptive/post48','adaptive/cold48'),('adaptive/post48','adaptive/flat48'),('adaptive/post48','adaptive/wrong48'),('adaptive/post48','equal'),('adaptive/post48','I'),('adaptive/post48','conditional'),('adaptive/step640','random/step640'),('adaptive/residual48','adaptive/post24'),('adaptive/post48','adaptive/refit48'),('adaptive/post48','random/refit48')]:
                            ia,ib=LABEL.index(one),LABEL.index(two);contrast(one+' vs '+two,ia,ib);contrast('confirmed '+one+' vs '+two,ia if kept[k][ia] else 0,ib if kept[k][ib] else 0)
                        contrast('portfolio adaptive vs random',portfolio[k]['adaptive'],portfolio[k]['random']);contrast('portfolio adaptive vs I',portfolio[k]['adaptive'],0)
                if ph=='trial':ph='blind'
                else:ph='ask';b+=1
                bl=None
            elif ev=='end':
                assert b==4 and bl is None
                for key,ct in [('episodes','completed'),('steps','episode_steps'),('prefix_only_steps','prefix_only')]:assert r['cost'][key]==sum(v[ct] for v in cost.values())
                assert r['cost']['physical_steps']==r['cost']['steps']+r['cost']['prefix_only_steps'] and r['cost']['unique_inquiry_pairs']==cost['ask']['pairs']
            else:raise ValueError(ev)
    return rows,cost
def write(name,rows):
    with (O/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert read(R/'exit.json')['complete'];O.mkdir();st=time.monotonic()
    with ProcessPoolExecutor(max_workers=C['workers']) as ex:out=list(ex.map(verify,C['sources']))
    cc=defaultdict(Counter)
    for _,cost in out:
        for ph,v in cost.items():cc[ph].update(v)
    for key in out[0][0]:write(key,[r for rows,_ in out for r in rows[key]])
    save(O/'account.json',dict(complete=True,cost=cc,seconds=time.monotonic()-st))
if __name__=='__main__':main()
