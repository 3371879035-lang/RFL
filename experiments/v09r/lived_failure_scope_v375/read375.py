"""Stored receipt readout. No environment, training, adoption, or fit using blind labels."""
from pathlib import Path
import sys,json,csv,gzip,os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
E=Path(__file__).resolve().parent;sys.path.insert(0,str(E.parents[2]/'src'));import rfl_lived_failure_scope_v375 as M
def rd(p):return json.loads(p.read_bytes())
def nz(p):
    with np.load(p,allow_pickle=False) as a:return dict(a)
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def signed(z0,z1,g):return np.where((z0&~z1)!=0,-1,(g&z1&~z0)!=0).astype(int)
C=rd(E/'contract.json');K=C['histories'];A=C['arms'];MAIN=('uniform','contrast');R=E/'run1'
def data_check(folder,rows,roots,g,raw):
    assert np.array_equal(signed(raw['z0'],raw['z1'],g[rows]),raw['y'])
    # Reconstruct the terminal & length for BOTH real interventions from saved route events.
    mapping={int(roots[l]):j for j,l in enumerate(rows)};z=np.full((len(rows),2),-1,int);n=z.copy()
    with gzip.open(folder/'routes.jsonl.gz','rt',encoding='utf8') as logs:
        for line in logs:
            v=json.loads(line)
            if v['ev']!='path' or v['r'] not in mapping:continue
            j=mapping[v['r']];a=int(v['slot'] is not None);assert z[j,a]<0
            z[j,a]=v['z'];n[j,a]=len(v['tr'])
    assert np.array_equal(z,np.c_[raw['z0'],raw['z1']]) and np.array_equal(n,np.c_[raw['n0'],raw['n1']])
def mem_from(s,t):
    m=M.Memory(C['ridge'],C['contrast_ridge'])
    for a,z in [('F',m.fail),('P',m.map),('C',m.chk)]:z.A=s[t+a+'A'];z.r=s[t+a+'r']
    m.gram=s[t+'G'];m.cross=s[t+'y'];return m
def check_mem(s,t,m):
    for a,z in [('F',m.fail),('P',m.map),('C',m.chk)]:
        assert np.allclose(s[t+a+'A'],z.A,atol=1e-8,rtol=1e-10) and np.allclose(s[t+a+'r'],z.r,atol=1e-8,rtol=1e-10)
    assert np.allclose(s[t+'G'],m.gram) and np.allclose(s[t+'y'],m.cross)
def score(x,base,q,qref,y,mask=None):
    mask=np.ones(len(y),bool) if mask is None else mask
    d=(x.astype(int)-base.astype(int))*y;g=int((mask&(d>0)).sum());b=int((mask&(d<0)).sum());cost=int(q[mask].sum()-qref[mask].sum())
    return dict(n=int(mask.sum()),changed=int((mask&(x!=base)).sum()),better=g,worse=b,reads=int(q[mask].sum()),extra_reads=cost,ticks=40*(g-b)-cost)
def list_metrics(t,v):
    for k,u in v.items():
        if isinstance(u,list):t.update({f'{k}{j}':e for j,e in enumerate(u)})
        else:t[k]+=u
def one(arg):
    i,w,root=arg;d=Path(root)/str(i);T=defaultdict(Counter);samples=[];ex=[];gamma=[];prev={k+'_'+a:np.zeros(M.D) for k in K for a in A};leave={};co=Counter();blind=Counter();hosts={}
    for wi in range(w+1):
        terminal=wi==w;entry=nz(d/('frozen.npz' if terminal else f'{wi:03}_entry.npz'))
        for k in K:
            for ar in A:
                t=k+'_'+ar;assert np.array_equal(prev[t],entry[t+'_live'])
        mem={k+'_'+ar:mem_from(entry,k+'_'+ar+'_') for k in K for ar in MAIN}
        backup={t:m.fail.head(m.r) for t,m in mem.items()}
        for ph,j in ([('blind',j) for j in range(C['blind_panels'])] if terminal else [(s,wi) for s in ['life','map','test','trial']]):
            folder=d/f'{j:03}_{ph}';p=nz(folder/'before.npz');done=rd(folder/'done.json');(blind if terminal else co).update(done['physical'])
            roots=p['root'];g=p['goal'];n=len(roots);at=np.arange(n)
            if ph=='life':
                ac=nz(folder/'actions.npz');ob=nz(folder/'observed.npz');sel=nz(folder/'replay_selection.npz');re=nz(folder/'replay_results.npz')
                # The ordinary and later physical streams are separately marked even if someone else used that action earlier.
                mapping={int(r):j for j,r in enumerate(roots)};table={ph0:np.full((n,2),-1,int) for ph0 in ('life','replay')};length={x:y.copy() for x,y in table.items()}
                with gzip.open(folder/'routes.jsonl.gz','rt',encoding='utf8') as logs:
                    for line in logs:
                        v=json.loads(line)
                        if v['ev']!='path' or v['r'] not in mapping:continue
                        l=mapping[v['r']];a=int(v['slot'] is not None);arr=table[v['ph']];assert arr[l,a]<0
                        arr[l,a]=v['z'];length[v['ph']][l,a]=len(v['tr'])
                assert np.array_equal(table['life'],ob['physical_z']) and np.array_equal(table['replay'],re['alt_z']) and np.array_equal(length['life'],ob['physical_n']) and np.array_equal(length['replay'],re['alt_n'])
                # When prospective algorithms take the same action its difference is exactly zero, unrun counterfactuals stay unknown.
                z=ob['physical_z'];known=np.all(z>=0,axis=1);y=np.zeros(n,int);y[known]=signed(z[known,0],z[known,1],g[known]);qc=lambda k,a:p[k+('_whole_q' if a=='whole' else '_loc_q')]
                for k in K:
                    b=ac[k+'_loc'];X=ac[k+'_X'];pr=ac[k+'_prior']
                    for ar in MAIN:
                        t=k+'_'+ar;v=ac[t].astype(int);own=ob[t];assert np.array_equal(own,z[at,v]);ii=sel[t]
                        assert np.all((own[ii]&g[ii])==0);alt=re['alt_z'][ii,1-v[ii]];assert (alt>=0).all()
                        z0=np.where(v[ii],alt,own[ii]);z1=np.where(v[ii],own[ii],alt);u=signed(z0,z1,g[ii]);dt=(1-2*b[ii].astype(int))*u;ga=(1-2*v[ii])*u;assert np.array_equal(dt,re[t+'_effect'])
                        mm=mem[t];mm.fail.add(X[ii],dt-pr[ii]);count=T['failure/'+k+'/'+ar]
                        count.update(ordinary=done['physical']['opened'],eligible=n,own_miss=int(((own&g)==0).sum()),paid_replays=len(ii),restored=int(((alt&g[ii])!=0).sum()),better=int((ga>0).sum()),worse=int((ga<0).sum()),neutral=int((ga==0).sum()),restored_but_not_signed_better=int((((alt&g[ii])!=0)&(ga<=0)).sum()),alt_steps=int(re['alt_n'][ii,1-v[ii]].sum()))
                    for ar in A+['whole','loc']:
                        t=k+'_'+ar;v=ac[t];assert np.all(known|(v==b))
                        if ar in A:assert np.array_equal(v,b^(M.score(X,pr,entry[t+'_live'])>0))
                        T['field/'+k+'/'+ar].update(score(v,b,qc(k,ar),qc(k,'loc'),y))
                    t=k+'_contrast'
                    if t in leave:
                        wod,wit,idx,fee=leave[t];v=ac[t];cand=b^(M.score(X,pr,wod)>0);assert np.array_equal(v,b^(M.score(X,pr,wit)>0))
                        changed=cand!=v;know=known&changed;dy=(v.astype(int)-cand.astype(int))*y
                        T['chain/'+k].update(accepted_wave_with_next=1,actions_changed=int(changed.sum()),labels_known=int(know.sum()),unknown=int((changed&~known).sum()),better=int((know&(dy>0)).sum()),worse=int((know&(dy<0)).sum()))
                        for sign in (1,-1):
                            jj=np.flatnonzero(know&(dy==sign))
                            if len(jj) and not any(o['k']==k and o['sign']==sign for o in ex):
                                l=int(jj[0]);ex.append(dict(source=i,k=k,sign=sign,prior_wave=wi-1,root=int(roots[l]),old_if_no_latest_replay=int(cand[l]),live_action=int(v[l]),baseline=int(b[l]),z0=int(z[l,0]),z1=int(z[l,1]),goal=int(g[l]),latest_replayed_roots=idx,trial_acceptance_ticks=fee))
                leave={}
            elif ph in ('map','test'):
                p0=nz(folder/'plans_and_predictions.npz');raw=nz(folder/'raw.npz');at2=raw['rows'];data_check(folder,at2,roots,g,raw);y=np.zeros(n,int);y[at2]=raw['y'];phys=set(at2.tolist());used=set()
                for k in K:
                    b=p0[k+'_base'];X=p0[k+'_x'];pr=p0[k+'_p'];delta=(1-2*b.astype(int))*y
                    for ar in MAIN:
                        t=k+'_'+ar;mm=mem[t];fc=p0[t+'_forecast'];plan=p0[t+'_index'];ix=plan.ravel();used.update(ix.tolist());assert set(ix)<=phys and np.allclose(fc,M.tastes(X,pr,mm.weights()),atol=1e-8,rtol=1e-8)
                        if ph=='map':mm.map.add(X[ix],delta[ix]-pr[ix])
                        else:
                            prob=p0[t+'_prob'];wt=(len(ix)/n)/prob;mm.pairs(X[plan],(delta-pr)[plan],wt)
                            if ar=='contrast':
                                old=p0[t+'_without_latest_failure_replay'];selected=len(set(ix)-set(old.ravel()));T['question/'+k].update(selected=len(ix),different=selected,pairs=len(plan),different_pairs=len({tuple(sorted(z)) for z in plan}-{tuple(sorted(z)) for z in old}))
                        list_metrics(T[ph+'/'+k+'/'+ar],done['stats'][t])
                assert used==phys
            else:
                raw=nz(folder/'raw.npz');y=raw['y'];a=nz(folder/'actions.npz')
                if terminal:data_check(folder,at,roots,g,raw)
                else:assert np.array_equal(signed(raw['z0'],raw['z1'],g),y)
                if ph=='trial':
                    prop=nz(d/f'{wi:03}_proposal.npz');ap=rd(d/f'{wi:03}_adopt.json')
                    for k in K:
                        for ar in MAIN:
                            t=k+'_'+ar+'_';check_mem(prop,t,mem[k+'_'+ar]);gamma.append(dict(source=i,k=k,arm=ar,wave=wi,gF=float(prop[t+'gamma'][0]),gP=float(prop[t+'gamma'][1])))
                for k in K:
                    t=k+'_';b=a[t+'loc'];X=a[t+'X'];pr=a[t+'prior'];q=p[k+'_loc_q'];dt=(1-2*b.astype(int))*y
                    for ar in A+['whole','loc']:
                        v=a[t+ar];ask=p[k+'_whole_q'] if ar=='whole' else q;rs=score(v,b,ask,q,y)
                        assert rs['ticks']==done['stats'][t+ar]['ticks']
                        if ar in A:assert np.array_equal(v,b^(M.score(X,pr,entry[t+ar+'_live'])>0))
                        if ph=='trial' and ar in A:
                            u=a[t+ar+'_new'];wn=prop[t+ar+'_fit'];assert np.array_equal(u,b^(M.score(X,pr,wn)>0))
                            margin=int(((u.astype(int)-v.astype(int))@y)*40);assert ap[t+ar]==margin
                            T['adopt/'+k+'/'+ar].update(offered=1,changed=int(np.any(u!=v)),adopted=int(margin>0))
                            if margin>0:
                                prev[t+ar]=wn
                                if ar=='contrast':
                                    # Refit the approved proposal excluding exactly this wave's own failure interventions, keeping map/test real receipts fixed.
                                    wo=mem[t+ar].weights(backup[t+ar])['scope'];sel0=nz(d/f'{wi:03}_life/replay_selection.npz')[t+ar]
                                    lr=nz(d/f'{wi:03}_life/before.npz')['root'];leave[t+ar]=wo,wn,lr[sel0].tolist(),margin
                        if terminal:
                            T['blind/'+k+'/'+ar].update(rs);samples.append(dict(source=i,k=k,arm=ar,panel=j,**rs))
                    if terminal:
                        for ref in ['whole','uniform','direct','no_failure','raw_failure','pooled']:
                            T['headtohead/'+k+'/'+ref].update(score(a[t+'contrast'],a[t+ref],q,p[k+'_whole_q'] if ref=='whole' else q,y))
                        w=mem[k+'_contrast'].weights();fc=a[t+'contrast_forecast']
                        for id0,name in enumerate(['F','P','S','B']):
                            mu=fc[:,id0];T['pred/'+k+'/'+name].update(n=n,sse=float(np.sum((mu-dt)**2)),signed=int((dt!=0).sum()),right=int(((np.sign(mu)==dt)&(dt!=0)).sum()))
                        rawF=fc[:,0]>0;scope=fc[:,2]>0;used=a[t+'contrast']!=b
                        for nm,mask in [('raw_all',rawF),('kept_candidate',rawF&scope),('removed_candidate',rawF&~scope),('added_candidate',~rawF&scope),('kept_live',rawF&used),('removed_live',rawF&~used),('added_live',~rawF&used)]:
                            T['where/'+k+'/'+nm].update(n=int(mask.sum()),good=int((mask&(dt>0)).sum()),bad=int((mask&(dt<0)).sum()),neutral=int((mask&(dt==0)).sum()))
                        nn=int(used.sum());rt=T['equal_actions/'+k];rt.update(changes=nn,actual=int(dt[used].sum()))
                        for nm in ('direct','raw_failure','no_failure','pooled'):
                            mu=M.score(X,pr,entry[t+nm+'_live']);ii=np.lexsort((p['coin'],-mu))[:nn];rt[nm]+=int(dt[ii].sum())
    return dict(counts=dict(T),fields=samples,chain=ex,gamma=gamma,train=co,held=blind)
def main():
    res=rd(R/'exit.json');assert res['complete'];o=R/'report';o.mkdir();T=defaultdict(Counter);src={};examples=[];gam=[];rows=[];c=Counter();b=Counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i,it in zip(C['sources'],pool.map(one,[(i,res['waves'],str(R)) for i in C['sources']])):
            for k,v in it['counts'].items():T[k].update(v)
            src[str(i)]={k:v for k,v in it['counts'].items() if k.startswith(('blind/','headtohead/','chain/','equal_actions/'))};rows+=it['fields'];examples+=it['chain'];gam+=it['gamma'];c.update(it['train']);b.update(it['held'])
    assert c==Counter(res['training']) and b==Counter(res['blind'])
    save(o/'summary.json',dict(waves=res['waves'],seconds=rd(R/'training_end.json')['elapsed'],counts=T,physical_training=c,physical_blind=b,sources=src));save(o/'trace.json',examples)
    for name,r in [('source_panel',rows),('scope_coefficients',gam)]:
        with (o/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(r[0]));w.writeheader();w.writerows(r)
if __name__=='__main__':main()
