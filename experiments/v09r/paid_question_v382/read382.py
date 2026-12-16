"""Read stored artifacts, replay prospective decisions, and price realized alternatives. Does not launch an environment."""
from pathlib import Path
import os,sys,json,gzip,argparse
for k0 in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k0]='1'
E=Path(__file__).resolve().parent;P1=E.parent/'prospective_sequence_v381';sys.path.insert(0,str(P1))
from read381 import rd,nz,save,np,K,Counter,defaultdict,ProcessPoolExecutor,P7,P8,anchor,unpack,value
from policy381 import TemporalPolicy
from question382 import Ask,Book,keys,design,ROLES
from compare382 import role_counts,notice_detail,split_check
def eq(x,y):
    if not np.array_equal(x,y):raise AssertionError(f'different: {np.shape(x)} versus {np.shape(y)}')
def close(x,y,tol=4e-7):
    assert np.allclose(x,y,rtol=tol,atol=tol),np.max(np.abs(np.asarray(x)-np.asarray(y)))
def summary_body(arg):
    root,i=arg;run=rd(root/('completion_after_pause.json' if root.name=='run1' else 'exit.json'));cfg=rd(root/'start.json')['cfg'];w=root/str(i);initial=nz(w/'initial.npz');frozen=nz(w/'frozen.npz');ok=rd(w/'adopt.json')
    qdir=P1/'run1'/str(i);p1={k:TemporalPolicy(qdir,k,'rfl') for k in K}
    src=nz(P7/'run1'/str(i)/'frozen.npz');src.update({key.replace('_live_','_proposal_'):v for key,v in src.items() if '_live_' in key});th=nz(P8/'run1'/str(i)/'frozen.npz');ad=rd(P8/'run1'/str(i)/'adopt.json')
    book={k:Book() for k in K};learn={k:Ask(initial[k+'_W'].shape[0],cfg) for k in K};credit=dict.fromkeys(K,0)
    def dcheck(d,k):
        t=k+'_';m=learn[k]
        for at in ('W','Wplus','delta','WG','prev','freq'):close(getattr(m,at),d[t+at])
        eq(credit[k],d[t+'credit'])
        for pre,tab in [('book',book[k].tab),('signal',m.local)]:
            want={a.tobytes():v for a,v in zip(d[t+pre+'_keys'],d[t+pre+'_counts'])};assert set(want)==set(tab)
            if tab:close(np.array([want[key] for key in tab]),np.array(list(tab.values())))
    # Only inherited paired PRACTICE outcomes can initialize a reference, not old trial/holdout labels.
    seen=set()
    for j in range(rd(P1/'run1'/'train_end.json')['waves']['practice']):
        zdir=qdir/f'{j:03}_practice';a=nz(zdir/'before.npz');p=nz(zdir/'early_commit.npz');o=nz(zdir/'observed.npz');li=p['sel'];g=a['goal'][li];seen.update(map(int,a['root']))
        for k in K:
            t=k+'_';zp=o[t+'parent_z_steps'][li,0];zz=o[t+'rfl_pair']
            book[k].put(keys(p[t+'core'][li],g),np.stack([value(zp,zz[:,f,0],g) for f in (0,1)],1))
    for k in K:dcheck(initial,k)
    seen_prior=len(seen);co=defaultdict(Counter);phc=defaultdict(Counter);cells={k:[] for k in K};examples={k:[] for k in K};trialticks={}
    for ph,times in [('practice',run['waves']),('trial',1),('blind',cfg['blind_panels'])]:
        if ph=='trial':
            for k in K:dcheck(frozen,k)
        tr=ph=='practice'
        for j in range(times):
            block=w/f'{j:03}_{ph}';be=nz(block/'before.npz');p=nz(block/'before_new_read.npz');u=nz(block/'issued_before_successor.npz');l=nz(block/'reached_issued.npz');z=nz(block/'observed.npz');done=rd(block/'done.json');pc=done['physical'];tail=nz(block/'tail.npz')['root_z_steps'];g=be['goal'];n=len(g);ii=np.arange(n)
            roots=set(map(int,be['root']))|set(map(int,tail[:,0]));assert len(roots)==pc['opened']==cfg['phases'][ph] and len(tail)+n==len(roots) and not seen.intersection(roots);seen.update(roots);phc[ph].update(pc)
            rng=np.random.default_rng(np.random.SeedSequence([cfg['lottery'],i,j,list(cfg['phases']).index(ph)]));eq(rng.random(n),be['coin']);eq(rng.permutation(n),p['order'])
            for field in ('random','coin','un','fake_u'):eq(rng.random(n),p[field])
            eq(rng.permutation(n),p['extra_order'])
            inherited=p['inherited_paid'];eq(inherited>=3,be['notice_mask']);eq(be['notice_mask'],np.logical_or.reduce([be[k+'_loc_q'] for k in K]))
            whole=np.logical_or.reduce([p[k+'_op_read'] for k in K]);eq(u['new_physical'],whole&(inherited<0));assert int(u['new_physical'].sum())==pc.get('new_operator_reads',0)
            if ph=='blind':
                ms=nz(block/'measurement_notice.npz');allun=np.logical_or.reduce([~be[k+'_loc_q'] for k in K]);eq(ms['mask'],allun&~whole&(inherited<0));assert int(ms['mask'].sum())==pc.get('new_audit_reads',0)
            routes={};requested=set();ssteps=0
            with gzip.open(block/'routes.jsonl.gz','rt',encoding='utf8') as fi:
                for line in fi:
                    h,e,a,zz,trace=json.loads(line);key=h,e,a;assert key not in routes and trace[1][0]+[trace[1][1]]==be['arr'][h].tolist() and 3<=len(trace)<=14
                    routes[key]=(zz,len(trace),trace[2][0]+[trace[2][1]]);ssteps+=len(trace)
            assert len(routes)==pc['routes'] and ssteps==pc['route_steps'] and pc['steps']==ssteps+int(tail[:,2].sum())+pc['overhead']
            for k in K:
                t=k+'_';core=p[t+'core'];bk=book[k];mdl=learn[k];ids=ii[~be[t+'loc_q']];elig=~be[t+'loc_q'];eq(ids,p[t+'ids']);goalkey=keys(core,g);hs=bk.read(goalkey);eq(hs,p[t+'history']);eq(core[:,43],p[t+'early']);eq(core[:,44:48],np.eye(4)[be['offer']]);close(core[:,48:61],unpack(be['arr']))
                plan=p1[k].begin(core,g);anc=plan['command'];eq(anc,p[t+'anchor']);close(plan['conditional_p'],p[t+'conditional_p']);close(plan['parent_p'],p[t+'parent_p']);x,b=design(core,g,plan['conditional_p'],plan['parent_p'],hs);close(b,p[t+'base'])
                s=mdl.predict(x,b,hs,goalkey,g,p['fake_u'])
                for key,v in s.items():close(v,p[t+key])
                # Separately reconstruct all operating selections and realized choices from the sealed menu.
                pr=s['ps'];cs=s['q'].argmax(2);eq(cs,s['cs']);c0=(pr[:,:,None]*s['q']).sum(1).argmax(1);eq(c0,s['c0']);fk=np.minimum(4,(p['fake_u'][:,None]>=np.cumsum(pr,1)).sum(1));eq(cs[ii,fk],s['fake'])
                free=np.where(s['expected'][:,1]>0,cs[ii,fk],c0);eq(s['free'],free)
                score=s['expected'][:,0]-np.maximum(0,s['expected'][:,1]);allowed=p['order'][elig[p['order']]];ag=np.zeros(n,bool);rg=ag.copy()
                for b0 in range(0,len(allowed),cfg['slate']):
                    part=allowed[b0:b0+cfg['slate']];top=part[np.argsort(-score[part],kind='stable')];buy=top[score[top]>cfg['price']][:len(part)//2];ag[buy]=True;rg[part[np.argsort(p['random'][part],kind='stable')[:len(buy)]]]=True
                eq(ag,p[t+'ask']);eq(rg,p[t+'random_ask']);sel=p[t+'sel'];wt=p[t+'weight'];ex=p[t+'extra'];shadow=p[t+'shadow'];ne=np.zeros((n,3),bool);ne[:,0]=True;ne[ii,anc]=True;obs=u[t+'notice'];acts={};queries={}
                if tr:
                    blocks=np.array_split(allowed,min(cfg['tickets'],len(allowed))) if len(allowed) else [];assert len(blocks)==len(sel);wanted=np.zeros(n,bool);wanted[sel]=True
                    for h,sub in enumerate(blocks):
                        top=sub[np.argmax(s['priority'][sub])];old=sub[np.argmax(s['previous_priority'][sub])];un=sub[int(p['un'][h]*len(sub))];direct=j>=cfg['warm_waves'] and p['coin'][h]<.5
                        eq(sel[h],top if direct else un);eq(shadow[h],old if direct else un)
                        pi=1/len(sub) if j<cfg['warm_waves'] else .5*(1/len(sub)+(top==sel[h]));close(wt[h],len(blocks)/(len(allowed)*pi))
                    eq(p[t+'credit_before'],credit[k]);eo=p['extra_order'];extra=eo[elig[eo]&~np.isin(eo,sel)][:((credit[k]+len(sel))//cfg['step_reserve'])];eq(ex,extra);ne[sel]=True;ne[ex]=True
                else:
                    wanted=ag|rg
                    for a in ROLES:
                        aq=ag if a=='active' else rg if a=='random' else np.zeros(n,bool);cmd=np.where(elig,dict(practice=s['plain'],more=s['more'],never=c0).get(a,free),anc)
                        cmd[aq]=cs[ii[aq],obs[aq]-3];eq(cmd,u[t+a+'_cmd']);eq(aq,u[t+a+'_query']);acts[a]=cmd;queries[a]=aq;ne[ii,cmd]=True
                        if ph=='blind':
                            eq(u[t+a+'_used'],cmd if ok[t+a] else anc);eq(u[t+a+'_used_query'],aq if ok[t+a] else np.zeros(n,bool))
                    if ph=='blind':ne[elig]=True
                eq(wanted,p[t+'op_read']);eq(obs>=3,wanted);assert np.all(obs[~wanted]==-1) and np.all(obs[wanted]<=7);hit=wanted&(inherited>=3);eq(obs[hit],inherited[hit])
                if ph=='blind':eq(ms['notice'][wanted],obs[wanted])
                eq(ne,u[t+'required_programs'])
                raw=np.full((n,3),-1,int);steps=raw.copy()
                for f in (0,1):
                    pf=t+str(f)+'_';li=ii if not f else ii[ne[:,2]];eq(li,l[pf+'ids'])
                    if not len(li):continue
                    ob=l[pf+'obs'];nat,loc=anchor(core[li],ob,g[li],src,th,ad,k,f);eq(nat,l[pf+'natural']);close(loc,l[pf+'local'],2e-5)
                    pl=dict(x=plan['x'][li],goal=g[li],command=np.full(len(li),f+1,int));resp=p1[k].respond(pl,ob,nat,l[pf+'local']);eq(resp,l[pf+'response']);es=p[t+'early']
                    for aidx,h in enumerate(li):
                        for c in ((0,1) if not f else (2,)):
                            if not ne[h,c]:continue
                            key=(int(h),int(es[h])^f,int(nat[aidx] if c==0 else resp[aidx]));vv=routes[key];requested.add(key);assert vv[2]==ob[aidx].tolist();raw[h,c],steps[h,c]=vv[:2]
                eq(raw,z[t+'z']);eq(steps,z[t+'steps']);yy=np.where(ne,value(raw[:,0,None],raw,g[:,None]),-9);eq(yy,z[t+'y'])
                if tr:
                    by=yy[sel,1:];stepbill=int(steps[ex,1:].sum());credit[k]+=len(sel)-stepbill;assert credit[k]>=0;eq(z[t+'credit_after'],credit[k]);eq(stepbill,z[t+'practice_extra_steps'])
                    r,m=mdl.update(x,b,hs,goalkey,sel,obs[sel]-3,by,wt,ex,yy[ex,1:],s);bk.put([goalkey[h] for h in sel],by)
                    ii0=np.arange(len(sel));actual=yy[sel,cs[sel,obs[sel]-3]]-yy[sel,c0[sel]];imag=(pr[sel]*yy[sel[:,None],cs[sel]]).sum(1)-yy[sel,c0[sel]];eq(actual,z[t+'test_real']);close(imag,z[t+'test_imag']);eq(actual,r);close(imag,m)
                    co[t+'practice_cost'].update(tickets=len(sel),candidates=2*len(sel),common_steps=int(steps[sel].sum()),ordinary_extra_cases=len(ex),ordinary_extra_routes=2*len(ex),ordinary_extra_steps=stepbill,ordinary_extra_better=int((yy[ex,1:]>0).sum()),ordinary_extra_worse=int((yy[ex,1:]<0).sum()),changed_next_ticket=int((sel!=shadow).sum()),live_signal_changed_cmd=int((cs[sel,obs[sel]-3]!=c0[sel]).sum()),real_probe_effect=int(r.sum()),expected_imag_probe_effect=float(m.sum()),nonzero_difference=int((np.abs(r-m)>1e-7).sum()),better_probe=int((r>0).sum()),worse_probe=int((r<0).sum()))
                else:
                    for a in ROLES:
                        rr=role_counts(yy,acts[a],anc,queries[a],elig);assert rr['ticks']==done['scores'][k][a];co[t+ph+'_'+a].update(rr)
                        if ph=='trial':assert ok[t+a]==(rr['ticks']>0);trialticks[t+a]=rr['ticks']
                        else:co[t+'kept_'+a].update(role_counts(yy,u[t+a+'_used'],anc,u[t+a+'_used_query'],elig))
                    if ph=='blind':
                        ss=ms['notice'];cn,exs=notice_detail(s,ids,ss,yy,acts,queries);co[t+'measure'].update(cn)
                        for vx in exs:
                            h=vx.pop('l');vx.update(source=i,root=int(be['root'][h]),origin=k,adopted=ok[t+'active'],goal=int(g[h]),early=int(p[t+'early'][h]),outcome_masks=raw[h].tolist(),route_steps=steps[h].tolist());examples[k].append(vx)
                        cells[k].extend((goalkey[h],int(ss[h]-3),yy[h].copy()) for h in ids)
            assert requested==set(routes)
    bounds={k:split_check(cells[k],38287019+i*17+t) for t,k in enumerate(K)}
    return dict(source=i,physical=dict(phc),cost=dict(co),accepted=ok,trial_ticks=trialticks,unspent=credit,checked_new_roots=len(seen)-seen_prior,bounds=bounds,examples=examples)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='run1');a=p.parse_args();root=E/a.root;run=rd(root/('completion_after_pause.json' if root.name=='run1' else 'exit.json'));cfg=rd(root/'start.json')['cfg'];assert run['complete'] and run['train_seconds']>=cfg['seconds'] if a.root=='run1' else run['complete']
    out=root/'audit';out.mkdir();ss=cfg['sources'];po=[];total=defaultdict(Counter);phys=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=min(6,len(ss))) as pool:
        for r in pool.map(summary_body,[(root,i) for i in ss]):
            po.append(r);save(out/(str(r['source'])+'.json'),r)
            for n,v in r['cost'].items():total[n].update(v)
            for n,v in r['physical'].items():phys[n].update(v)
    for ph in ('practice','trial','blind'):assert Counter(phys[ph])==Counter(run['physical'][ph])
    bounds={};adopts={};credit={}
    for k in K:
        t=k+'_';items=[r['bounds'][k] for r in po];bb=Counter()
        for q in items:bb.update({n:v for n,v in q.items() if n!='null'})
        null=np.sum([q['null'] for q in items],axis=0);bounds[k]=dict(**bb,random_increment_mean=float(null.mean()),random_increment_q05_q95=np.quantile(null,[.05,.95]).tolist(),random_ge_true=int((null>=bb['true_split_increment']).sum()),draws=len(null))
        adopts[k]={a:sum(r['accepted'][t+a] for r in po) for a in ROLES};credit[k]=sum(r['unspent'][k] for r in po)
    save(out/'summary.json',dict(complete=True,sources=ss,checked_new_roots=sum(r['checked_new_roots'] for r in po),train_seconds=run['train_seconds'],waves=run['waves'],cost=total,physical=phys,bounds=bounds,accepted=adopts,unspent=credit))
    print(json.dumps(dict(status='saved trace replay OK',roots=sum(r['checked_new_roots'] for r in po),accepted=adopts,bounds=bounds),ensure_ascii=True))
if __name__=='__main__':main()
