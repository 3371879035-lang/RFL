"""Reconstruct every measured intervention result, ordinary selection and final action from sealed files and receipts."""
from run368 import *
import json
from collections import defaultdict
import read366 as audit
from scipy.special import softmax
O=R/'report'
def audit_fit(i,b,H,A,rr):
    ww=rd(P0/f'{i}_{b}_weights.npz');center,radius=H['center'],float(H['radius']);h0=A['h'][A['ok'],1:].astype(float)
    np.testing.assert_allclose(center,h0.mean(0));assert np.isclose(radius,np.linalg.norm(h0-center)/np.sqrt(len(h0)))
    ix={int(r):j for j,r in enumerate(A['root'])}
    for k in K:
        rows=[r for r in rr if (r['bout'],r['k'])==(str(b),k)];assert len(rows)==36;js=[ix[int(r['root'])] for r in rows]
        weights=np.array([1/(int(r['slate'])*float(r['selected_q'])) for r in rows])
        orig=A['orig'][js];go=A['goal'][js];u=np.array([B.utility(int(r['no_request']),int(r['request']),int(r['goal'])) for r in rows]);y=(1-2*orig.astype(int))*u+1
        assert np.array_equal(ww[k][0],H[k][0]) and np.array_equal(ww[k][5],H[k][1])
        f=np.column_stack((np.ones(36),(A['h'][js,1:]-center)/radius))
        for c,nm in enumerate(LABEL[2:],2):
            z=f.copy()
            if nm=='wrong_context36':
                for o,g in set(zip(orig,go)):
                    jj=np.flatnonzero((orig==o)&(go==g));z[jj]=f[np.roll(jj,1)]
            if nm=='common36':z=z[:,:1]
            p=H[k+'_'+nm];base=A['l'][js]+A['h'][js]@H[k][0]
            q=softmax(base+z@p,axis=1);q[np.arange(36),y]-=1;grad=z.T@(q*weights[:,None])+C['read_ridge']*p
            assert abs(grad).max()<2e-5
            ff=np.column_stack((np.ones(len(A['h'])),(A['h'][:,1:]-center)/radius))
            if nm=='common36':ff=ff[:,:1]
            assert abs(A['h']@(H[k][c]-H[k][0])-ff@p).max()<1.e-6
def worker(i):
    B.setup_cpu();sn=audit.weights(B.prev359.R/f'{i}_scope.pt');pn=audit.weights(B.prev361.R/f'{i}_prior.pt');b=0;ph='test';bl=None;cc=defaultdict(Counter);rows=[];contr=[]
    with (P0/'report'/'learning_receipts.csv').open(encoding='utf-8-sig',newline='') as f:rr=[r for r in csv.DictReader(f) if r['source']==str(i)]
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);ev=r['ev']
            if ev=='origin':assert r['seed']==C['seed']+i
            elif ev=='open':
                assert r['ph']==ph and bl is None
                if ph=='test':
                    H=rd(R/f'{i}_{b}_weights.npz');A=rd(P0/f'{i}_{b}_discover.npz');audit_fit(i,b,H,A,rr);kept=None
                    support=rd(HIST/f'{i}_{b}_support.npz')
                ids=r['ids'];n=C['n'][ph]//6;assert ids==[C['starts'][ph]+side*100000+z*C['stride']+b*n+j for j in range(n) for z in range(3) for side in (0,1)]
                bl=dict(r,index={v:j for j,v in enumerate(ids)},paths=defaultdict(dict),sealed=False);cc[ph]['screens']+=len(ids)
            elif ev=='arrive':assert r['ids']==bl['ids'];bl['arrival']=r
            elif ev=='pre':
                assert r['ph']==ph and r['bout']==b and not bl['paths']
                js,idx,off,phi,q,m0=audit.independent_book(r,bl);mm=B.state(i,old.C['origins'][b]);pre=m0+phi@mm.theta;audit.near(r['pre'],pre)
                x=audit.desc(r,bl,js,q,pre,np.maximum(0.,(phi*(phi@mm.P)).sum(1))**.5)
                hx=support['phi'];beta=phi@np.linalg.solve(np.linalg.inv(mm.P)+hx.T@hx,hx.T)
                _,full=audit.alts(sn,support['x'],x,pre,beta,support['u'],support['e']);audit.near(r['full'],full)
                z=rd(R/f'{i}_{b}_{ph}.npz');hn,ln=audit.neural(B.design(x,pre,np.asarray(r['full'])).astype(float),pn);audit.near(hn,z['h']);audit.near(ln,z['l'])
                Z=pre>0;ok=Z==(np.array(r['full'])>0);go=np.array(bl['goal'])[js]
                for kk,v in [('root',r['ids']),('orig',Z),('ok',ok),('goal',go)]:assert np.array_equal(z[kk],v)
                margin={};M={}
                for k in K:
                    margin[k]=(z['l'][:,2]-z['l'][:,0])[:,None]+z['h']@(H[k][:,:,2]-H[k][:,:,0]).T
                    M[k]=Z[:,None]^(ok[:,None]&(margin[k]>0));assert np.array_equal(M[k],z[k])
                bl.update(roots=r['ids'],ix=idx,offer=off,go=go,Z=Z,ok=ok,M=M)
            elif ev=='seal':assert r['ph']==ph and r['choices']==kept and not bl['paths'];bl['sealed']=True
            elif ev=='scope':
                assert bl['sealed'] and not bl['paths'];v=np.zeros(len(ok),bool)
                for m in M.values():v|=(m!=Z[:,None]).any(1)
                v[np.flatnonzero(ok&~v)[::8]]=True;assert r['pair']==np.flatnonzero(v).tolist();bl['mask']=v
            elif ev=='path':
                assert r['ph']==ph and 'mask' in bl;audit.checked_path(bl,r);cc[ph].update(completed=1,episode_steps=len(r['tr']))
            elif ev=='finished':
                assert r['ph']==ph;p=audit.panel(bl);cc[ph]['prefix_only']+=p['extra_prefix']
                sc={k:audit.delta(m,m[:,0],p['u'],p['mask']).tolist() for k,m in M.items()};assert sc==r['scores']
                if ph=='test':kept={k:[int(v>0) for v in a] for k,a in sc.items()}
                assert kept==r['kept']
                for k,m in M.items():
                    for c,nm in enumerate(LABEL):
                        for rule,j in [('raw',c)]+([('confirmed',c if kept[k][c] else 0)] if ph=='blind' else []):
                            s=audit.perf(p,m,j);s['vsI']=s.pop('vsG')
                            mu=np.r_[1.,H['center']]@((H[k][j]-H[k][0])@np.array([-1.,0.,1.]))
                            const=bl['Z']^(ok&(margin[k][:,0]+mu>0));gain=(m[:,j]!=m[:,0]);same=gain&(const!=m[:,0]);flip=~same&gain
                            d=m[:,j].astype(int)-m[:,0].astype(int)
                            rows.append(dict(source=i,bout=b,k=k,phase=ph,rule=rule,name=nm,chosen=LABEL[j],take=kept[k][c],common_sufficient=int(same.sum()),
                                common_net=int(d[same]@p['u'][same]),conditional_necessary=int(flip.sum()),conditional_net=int(d[flip]@p['u'][flip]),**s))
                    if ph=='blind':
                        for rule in ('raw','confirmed'):
                            def sel(j):return j if rule=='raw' or kept[k][j] else 0
                            for a in [0,1,3,4]:
                                d=m[:,sel(2)].astype(int)-m[:,sel(a)].astype(int);v=d!=0;assert not (v&~p['mask']).any();fval=d[v]*p['u'][v]
                                contr.append(dict(source=i,bout=b,k=k,rule=rule,first=LABEL[2],second=LABEL[a],actions=int(v.sum()),better=int((fval>0).sum()),worse=int((fval<0).sum()),net=int(fval.sum())))
                if ph=='test':ph='blind'
                else:b+=1;ph='test'
                bl=None
            elif ev=='end':
                assert b==4 and bl is None
                for key,ct in [('episodes','completed'),('steps','episode_steps'),('prefix_only_steps','prefix_only')]:assert r['cost'][key]==sum(v[ct] for v in cc.values())
                assert r['cost']['physical_steps']==r['cost']['steps']+r['cost']['prefix_only_steps']
            else:raise ValueError(ev)
    return rows,contr,cc
def dump(name,rows):
    with (O/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def main():
    assert read(R/'exit.json')['complete'];pins=read(R/'freeze.json')['pins'];assert pins==B.pin([ROOT/k for k in pins]);O.mkdir();st=time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as ex:outs=list(ex.map(worker,C['sources']))
    rows=[r for rs,_,_ in outs for r in rs];contr=[r for _,rs,_ in outs for r in rs];dump('policies',rows);dump('comparisons',contr)
    cc=defaultdict(Counter)
    for _,_,cs in outs:
        for ph,a in cs.items():cc[ph].update(a)
    summary={}
    for k in K:
        result={}
        for nm in LABEL:
            for rule in ('raw','confirmed'):
                rr=[r for r in rows if (r['k'],r['phase'],r['name'],r['rule'])==(k,'blind',nm,rule)];out={q:sum(r[q] for r in rr) for q in ['vsI','different','improved','worse','common_sufficient','common_net','conditional_necessary','conditional_net','timely','intact','both','take','tasks']}
                out['lineages']=[sum(r['vsI'] for r in rr if r['source']==i) for i in C['sources']];result[nm+'/'+rule]=out
        result['paired']={}
        for other in [LABEL[j] for j in (0,1,3,4)]:
            for rule in ('raw','confirmed'):
                rr=[r for r in contr if (r['k'],r['second'],r['rule'])==(k,other,rule)]
                t={q:sum(r[q] for r in rr) for q in ['actions','better','worse','net']};t['lineages']=[sum(r['net'] for r in rr if r['source']==i) for i in C['sources']];result['paired'][other+'/'+rule]=t
        summary[k]=result
    save(O/'report.json',dict(complete=True,cost=cc,summary=summary,seconds=time.monotonic()-st))
if __name__=='__main__':main()
