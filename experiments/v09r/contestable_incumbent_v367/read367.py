"""Post-run readout. No environment imports are executed as studies and no new paths are sampled."""
from arena367 import *
import json
from collections import defaultdict
from scipy.special import expit,softmax
import read366 as audit
REPORT=R/'report'
LABEL=['I','G','archive','forecast',*N]
def pre(bl,r,H,s,i,b,sn,pn,fn):
    js,idx,off,phi,q,m0=audit.independent_book(r,bl);mm=B.state(i,C['origins'][b])
    pre=m0+phi@mm.theta;audit.near(r['pre'],pre)
    x=audit.desc(r,bl,js,q,pre,np.maximum(0.,(phi*(phi@mm.P)).sum(1))**.5)
    hx=s['phi'];beta=phi@np.linalg.solve(np.linalg.inv(mm.P)+hx.T@hx,hx.T)
    _,full=audit.alts(sn,s['x'],x,pre,beta,s['u'],s['e']);audit.near(r['full'],full)
    # Serialized readings are checked against the earlier neural/public book, not used as terminal outcomes.
    h,l=audit.neural(B.design(x,pre,np.asarray(r['full'])).astype(float),pn)
    z=rd(R/f"{i}_{b}_{r['ph']}.npz");audit.near(h,z['h']);audit.near(l,z['l']);audit.near(x[:,:36],z['x'])
    f=(z['x']-fn['center'])/fn['scale']
    for n in [0,2,4]:
        f=f@fn[f'net.{n}.weight'].T+fn[f'net.{n}.bias']
        if n!=4:f*=expit(f)
    pp=expit(f);audit.near(pp[:,0]*(2*pp[:,1]-1),z['mu'])
    orig=pre>0;eligible=orig==(np.asarray(r['full'])>0);goal=np.asarray(bl['goal'])[js]
    for key,v in [('orig',orig),('root',r['ids']),('ok',eligible),('goal',goal)]:assert np.array_equal(z[key],v)
    def actions(ww):return orig[:,None]^(eligible[:,None]&((z['l'][:,2]-z['l'][:,0])[:,None]+z['h']@(ww[:,:,2]-ww[:,:,0]).T>0))
    cat={k:actions(Wset(st)) for k,st in H.items()}
    for k,m in cat.items():assert np.array_equal(z[k],pack(m))
    bl.update(roots=r['ids'],ix=idx,offer=off,go=goal,Z=orig,ok=eligible,cat=cat,actions=actions,pub=z)
def re_draw(bl,i,b,k):
    gen=rng(i,b,k,'discover');m=bl['cat'][k];d=(m!=m[:,:1]).any(1);seq=gen.permutation(np.flatnonzero(bl['ok']))
    order=np.r_[seq[d[seq]],seq[~d[seq]]];n=C['discovery_questions'];boxes=[gen.permutation(order[j::n]) for j in range(n)];coins=gen.random(n)
    result=[]
    for box,coin in zip(boxes,coins):
        dq=d[box];q=np.ones(len(box))/len(box)
        if dq.any():q=.5*q+.5*dq/dq.sum()
        c=np.cumsum(q);c[-1]=1.;j=int(np.searchsorted(c,coin,'right'));result.append([int(box[j]),float(q[j]),len(box)])
    return result
def redo_orders(bl,i,b,k):
    m,p=bl['M'][k],bl['cat'][k];order=rng(i,b,k,'duel').permutation(np.flatnonzero(bl['ok']))
    all_dis=((m[order]!=m[order,0,None]).any(1)|(p[order]!=m[order,0,None]).any(1))
    plans={};ns={}
    for ci,nm in enumerate(N,4):
        direct=order[m[order,ci]!=m[order,0]];ns[nm]=len(direct);n=min(len(direct),36)
        plans[nm]={a:v.tolist() for a,v in dict(direct=direct[:n],wide=order[all_dis][:n],random=order[:n],wide_full=order[all_dis][:36 if n else 0]).items()}
    return plans,ns
def vote(order,cache,M,ci,tag,ns):
    horizon=int(tag[1:]);bound=min(horizon,ns) if tag[0]=='n' else len(order)
    total=0;spent=0;saw=0;relevant=0;wins=0;loss=0;flips=0
    for j in order[:bound]:
        u,n0,n1,*_=cache[j];cost=n0+n1-1
        if tag[0]=='s' and spent+cost>horizon:spent=horizon;break
        val=(int(M[j,ci])-int(M[j,0]))*u;flips+=int((total>0)!=(total+val>0))
        total+=val;wins+=int(val>0);loss+=int(val<0);relevant+=int(M[j,ci]!=M[j,0]);saw+=1;spent+=cost
    return dict(n=saw,cost=spent,relevant=relevant,positive=wins,negative=loss,gain=total,take=int(total>0),flips=flips)
def verify(i):
    B.setup_cpu();sn=audit.weights(B.prev359.R/f'{i}_scope.pt');pn=audit.weights(B.prev361.R/f'{i}_prior.pt');fn=audit.weights(p.FIT/f'{i}.pt')
    cost=defaultdict(Counter);book={};seen=set();rows=defaultdict(list);b=0;stage='start';arch=archives(i)
    with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
        for line in f:
            r=json.loads(line);ev=r['ev'];ph=r.get('ph');bl=book.get(ph)
            if ev=='origin':assert r['i']==i and r['seed']==C['arena_seed']+i
            elif ev=='open':
                assert stage==dict(discover='start',renew='qualified',duel='locked',confirm='voted',blind='adopted')[ph]
                if ph=='discover':H={k:rd(HIST/f'{i}_{b}_{k}_6.npz') for k in K};s=rd(HIST/f'{i}_{b}_support.npz');W=None
                roots=r['ids'];n=C['n'][ph]//6
                assert roots==[C['starts'][ph]+side*100000+z*C['stride']+b*n+j for j in range(n) for z in range(3) for side in (0,1)]
                assert not seen.intersection(roots);seen.update(roots);cost[ph]['screens']+=len(roots)
                book[ph]=dict(r,index={v:j for j,v in enumerate(roots)},paths=defaultdict(dict),allowed=None)
            elif ev=='arrive':
                assert r['ids']==bl['ids'];bl['arrival']=r
            elif ev=='pre':
                assert r['bout']==b and not bl['paths'];pre(bl,r,H,s,i,b,sn,pn,fn)
                if ph=='renew':bl['M']={k:bl['cat'][k][:,trio[k]] for k in K}
                elif W is not None:bl['M']={k:bl['actions'](w) for k,w in W.items()}
            elif ev=='qualify':
                assert stage=='start';A=book['discover'];trio={}
                for k,m1 in A['cat'].items():
                    m=m1.astype(int);fa=audit.choose((m-m[:,[0]]).T@A['pub']['mu'],np.r_[0,H[k]['mask'].sum(1)])
                    trio[k]=[arch[b,k],0,fa]
                assert r['trio']==trio;stage='qualified'
            elif ev=='ordinary_seal':
                assert not bl['paths'] and ph in ('renew','confirm','blind');bl['sealed']=True
            elif ev=='scope':
                assert bl['sealed'];var=np.zeros(len(bl['Z']),bool)
                for m in bl['M'].values():var|=(m!=bl['Z'][:,None]).any(1)
                var[np.flatnonzero(bl['ok']&~var)[::8]]=True
                assert r['pair']==np.flatnonzero(var).tolist();bl['mask']=var;bl['allowed']=set(bl['ids'])
            elif ev=='path':
                assert bl['allowed'] is not None and r['r'] in bl['allowed'];audit.checked_path(bl,r);cost[ph].update(completed=1,episode_steps=len(r['tr']))
            elif ev=='ordinary_result':
                panel=audit.panel(bl);cost[ph]['prefix_only']+=panel['extra_prefix'];scores={k:audit.delta(m,m[:,0],panel['u'],panel['mask']).tolist() for k,m in bl['M'].items()}
                assert r['gains']==scores
                if ph=='renew':renew=scores;stage='measured';del book[ph]
                elif ph=='confirm':cf=scores;stage='confirmed';del book[ph]
                else:
                    for k,m in bl['M'].items():
                        mets=[audit.perf(panel,m,j) for j in range(len(LABEL))]
                        for obj in mets:obj['vsI']=obj.pop('vsG')
                        for j,obj in enumerate(mets):obj['vsG']=scores[k][j]-scores[k][1]
                        def record(name,method,cut,pick,proposal):
                            rows['policies'].append(dict(source=i,bout=b,k=k,candidate=name,method=method,cut=cut,chosen=LABEL[pick],inc_index=I[k],**mets[pick]))
                        for j,nm in enumerate(LABEL):record(nm,'raw','whole',j,j)
                        mm=bl['cat'][k];all_agree=(mm==mm[:,[0]]).all(1)
                        # True binding vs displaced binding, and the marginal 18 tickets:
                        # count actual changed decisions, not merely the difference of two scores.
                        for a1,a2 in [('fit36','sham36'),('fit36','fit18'),('fit36','catalog36')]:
                            for rule in ('raw','ordinary','direct+ordinary'):
                                def selected(n):
                                    take=rule=='raw' or (gate[k][n]['ordinary'] and (rule=='ordinary' or votes[k][n]['direct']['n36']['take']))
                                    return LABEL.index(n) if take else 0
                                i1,i2=selected(a1),selected(a2);da=m[:,i1].astype(int)-m[:,i2].astype(int)
                                for where,g in [('all',da!=0),('old_unanimous',(da!=0)&all_agree)]:
                                    assert not np.any(g&~panel['mask'])
                                    uv=da[g]*panel['u'][g]
                                    rows['changes'].append(dict(source=i,bout=b,k=k,first=a1,second=a2,rule=rule,where=where,
                                         decisions=int(g.sum()),better=int((uv>0).sum()),worse=int((uv<0).sum()),neutral=int((uv==0).sum()),net=int(uv.sum())))
                        for ci,nm in enumerate(N,4):
                            changed=m[:,ci]!=m[:,0];novel=changed&all_agree
                            signed=(m[novel,ci].astype(int)-m[novel,0].astype(int))*panel['u'][novel]
                            rows['novelty'].append(dict(source=i,bout=b,k=k,candidate=nm,changed=int(changed.sum()),outside_catalog=int(novel.sum()),wins=int((signed>0).sum()),loss=int((signed<0).sum()),net=int(signed.sum())))
                            use=gate[k][nm]['ordinary'];record(nm,'ordinary','whole',ci if use else 0,ci);record(nm,'G_gate','whole',ci if gate[k][nm]['againstG'] else 0,ci)
                            for method,vs in votes[k][nm].items():
                                for cut,v in vs.items():
                                    record(nm,method,cut,ci if v['take'] else 0,ci)
                                    record(nm,method+'+ordinary',cut,ci if v['take'] and use else 0,ci)
                    stage='blind_done';del book[ph]
            elif ev=='incumbent':
                assert stage=='measured';I={k:trio[k][max(range(3),key=lambda j:renew[k][j])] for k in K}
                assert r['I']==I;stage='incumbent'
                for k in K:
                    rows['renewal'].append(dict(source=i,bout=b,k=k,archive=trio[k][0],forecast=trio[k][2],I=I[k],g_vs_archive=renew[k][1],forecast_vs_archive=renew[k][2]))
            elif ev=='discovery_seal':
                assert stage=='incumbent' and not A['paths'];ask={k:re_draw(A,i,b,k) for k in K}
                assert ask==r['ask'];A['allowed']={A['roots'][j] for items in ask.values() for j,q,n in items};stage='discovering'
            elif ev=='freeze':
                assert stage=='discovering' and set(A['paths'])==A['allowed'];W=rd(R/f'{i}_{b}_weights.npz')
                totals=len(A['allowed']);cost['discover'].update(prefix_only=len(A['ids'])-totals,pairs=totals)
                for k,items in ask.items():
                    j=np.array([z[0] for z in items]);q=np.array([z[1] for z in items]);w=1/(q*np.array([z[2] for z in items]))
                    facts=[audit.fact(A,jj) for jj in j];u=np.array([f[0] for f in facts]);m=A['cat'][k].astype(int)
                    z=(m[j]-m[j,[I[k]]][:,None]).T@(u/q);top=np.flatnonzero(abs(z-z.max())<=1e-10);sz=np.r_[0,H[k]['mask'].sum(1)]
                    cat=I[k] if I[k] in top else min(top.tolist(),key=lambda j:(sz[j],j));assert r['cat'][k]==cat
                    old=Wset(H[k])
                    for ix,jold in [(0,I[k]),(1,0),(2,trio[k][0]),(3,trio[k][2]),(6,cat)]:assert np.array_equal(W[k][ix],old[jold])
                    orig=A['Z'][j];goal=A['go'][j];sham=u.copy()
                    for o,g in set(zip(orig,goal)):
                        bucket=np.flatnonzero((orig==o)&(goal==g));sham[bucket]=u[np.roll(bucket,1)]
                    h=A['pub']['h'][j];l=A['pub']['l'][j]
                    pa=A['actions'](W[k])[j]
                    for t,(ii,fact) in enumerate(zip(j,facts)):
                        val,n0,n1,z0,z1=fact
                        rows['learning_receipts'].append(dict(source=i,bout=b,k=k,t=t+1,root=A['roots'][ii],goal=int(goal[t]),I=int(pa[t,0]),fit18=int(pa[t,4]),fit36=int(pa[t,5]),
                            sham36=int(pa[t,7]),selected_q=float(q[t]),slate=items[t][2],no_request=z0,request=z1,u=int(val),steps=n0+n1-1))
                    for ci,nm in [(4,'fit18'),(5,'fit36'),(7,'sham36')]:
                        n=18 if ci==4 else 36;label=sham if ci==7 else u;y=1+(1-2*orig[:n].astype(int))*label[:n]
                        prob=softmax(l[:n]+h[:n]@W[k][ci],axis=1);prob[np.arange(n),y]-=1
                        grad=h[:n].T@(w[:n,None]*prob)+C['ridge']*(W[k][ci]-old[I[k]])
                        assert abs(grad).max()<2e-5 and np.isclose(abs(grad).max(),r['stats'][k][nm]['maxgrad'],atol=1e-9)
                        rows['training'].append(dict(source=i,bout=b,k=k,candidate=nm,questions=n,unique=len(set(j[:n])),nonzero=int(np.count_nonzero(label[:n])),steps=sum(v[1]+v[2]-1 for v in facts[:n]),wrong_binding=int((label[:n]!=u[:n]).sum()),maxgrad=float(abs(grad).max()),move=r['stats'][k][nm]['move']))
                del book['discover'];A=None;stage='locked'
            elif ev=='duel_seal':
                assert stage=='locked';D=book['duel'];orders={};count={}
                for k in K:orders[k],count[k]=redo_orders(D,i,b,k)
                assert orders==r['plan'] and count==r['census'];want={j for a in orders.values() for v in a.values() for ar in v.values() for j in ar}
                D['allowed']={D['roots'][j] for j in want};stage='dueling'
            elif ev=='votes':
                assert stage=='dueling' and D['allowed']==set(D['paths']);cache={j:audit.fact(D,j) for j in want}
                cost['duel'].update(prefix_only=len(D['ids'])-len(want),pairs=len(want));votes=r['results']
                for k in K:
                    m=D['M'][k]
                    for ci,nm in enumerate(N,4):
                        for met,seq in orders[k][nm].items():
                            for tag in ('n6','n18','n36','s320','s640'):
                                v=vote(seq,cache,m,ci,tag,36 if met=='wide_full' else count[k][nm]);assert v==votes[k][nm][met][tag]
                                rows['votes'].append(dict(source=i,bout=b,k=k,candidate=nm,method=met,cut=tag,available=count[k][nm],**v))
                        # One ordered, real two-branch record per direct question for concrete examples.
                        for t,j in enumerate(orders[k][nm]['direct'],1):
                            u,n0,n1,z0,z1=cache[j];v=(int(m[j,ci])-int(m[j,0]))*u
                            rows['direct_receipts'].append(dict(source=i,bout=b,k=k,candidate=nm,t=t,root=D['roots'][j],goal=int(D['go'][j]),I=int(m[j,0]),C=int(m[j,ci]),no_request=z0,request=z1,sign=v,steps=n0+n1-1))
                del book['duel'];D=None;stage='voted'
            elif ev=='adopt':
                assert stage=='confirmed';gate={k:{nm:dict(ordinary=int(cf[k][ci]>0),againstG=int(cf[k][ci]>cf[k][1])) for ci,nm in enumerate(N,4)} for k in K}
                assert gate==r['gate']
                for k in K:
                    for ci,nm in enumerate(N,4):
                        rows['confirm'].append(dict(source=i,bout=b,k=k,candidate=nm,I=I[k],vsI=cf[k][ci],vsG=cf[k][ci]-cf[k][1],**gate[k][nm]))
                stage='adopted'
            elif ev=='bout_end':assert stage=='blind_done' and not book and r['bout']==b;b+=1;stage='start'
            elif ev=='end':
                assert b==8 and stage=='start';cc=r['cost']
                for key,ct in [('episodes','completed'),('steps','episode_steps'),('prefix_only_steps','prefix_only')]:assert cc[key]==sum(v[ct] for v in cost.values())
                assert cc['physical_steps']==cc['steps']+cc['prefix_only_steps'] and cc['duel_pairs']==cost['duel']['pairs'] and cc['discovery_pairs']==cost['discover']['pairs']
                assert cc==read(R/f'{i}.json')
            else:raise ValueError(ev)
    return rows,cost
def output(name,rows):
    with (REPORT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    assert read(R/'exit.json')['complete'];REPORT.mkdir();st=time.monotonic()
    with ProcessPoolExecutor(max_workers=C['workers']) as ex:outs=list(ex.map(verify,C['sources']))
    total=defaultdict(Counter)
    for rows,cost in outs:
        for ph,cc in cost.items():total[ph].update(cc)
    for key in outs[0][0]:output(key,[v for rows,_ in outs for v in rows[key]])
    save(REPORT/'account.json',dict(complete=True,sources=8,bouts_per_source=8,cost=total,seconds=time.monotonic()-st))
if __name__=='__main__':main()
