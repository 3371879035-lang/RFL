"""Stored chronological audit of the early commitment, observed late frame, actual paths and whole trials."""
from pathlib import Path
import os,sys,json,csv,gzip
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from scipy.linalg import solve
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;R=E/'run1';P5=E.parent/'lived_failure_scope_v375';A=('pre','post');K=('U','T');V=13;D=63
def rd(p):return json.loads(p.read_bytes())
def nz(p):
    with np.load(p,allow_pickle=False) as f:return dict(f)
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
C=rd(E/'contract.json')
def frame(d):return np.c_[d[:,1:8]/6.,(d[:,8]&1)!=0,(d[:,8]&2)!=0,np.eye(4)[d[:,9]]]
def design(x,v,e,g):return np.c_[x,v,v*(2*e.astype(int)-1)[:,None],v*np.where(g==1,1.,-1.)[:,None]]
def fit(x,y):
    x=np.vstack(x);y=np.vstack(y);A=x.T@x;return solve(A+np.diag(C['ridge']*(.02+np.diag(A)/len(x))),x.T@y,assume_a='pos',check_finite=False)
def yval(a,b,g):return np.where((a&~b)!=0,-1,(g&b&~a)!=0).astype(int)
def cmd(x,v,e,g,w):return np.argmax(np.c_[np.zeros(len(x)),np.clip(design(x,v,e,g)@w,-1,1)],axis=1)
def one(args):
    i,root,w,pans=args;world=Path(root)/str(i);earlyold=nz(P5/'run1'/str(i)/'frozen.npz')
    totals=defaultdict(Counter);source=[];ex=[];tco=Counter();bco=Counter();past={k:defaultdict(list) for k in K};prior={};live={};allroots=set()
    zero=lambda:(np.zeros((D,V)),np.zeros((D+3*V,4)))
    for k in K:
        for a in A:prior[k,a]=zero();live[k,a]=zero()
    for ph,j in [item for h in range(w) for item in [('practice',h),('trial',h)]]+[('blind',h) for h in range(pans)]:
        folder=world/f'{j:02}_{ph}';before=nz(folder/'before.npz');bs=nz(folder/'early_seal.npz');late=nz(folder/'reached_action_seal.npz');raw=nz(folder/'raw.npz');done=rd(folder/'done.json')
        (bco if ph=='blind' else tco).update(done['physical']);roots=before['root'];assert len(set(roots))==len(roots) and not set(roots)&allroots;allroots.update(roots)
        trace={};mp={int(r):j for j,r in enumerate(roots)}
        with gzip.open(folder/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                v=json.loads(line)
                if v['ev']!='late_path':continue
                key=(mp[v['root']],v['early'],v['late']);tr=v['tr'];assert key not in trace
                trace[key]=(v['z'],len(tr),tr[2][2],tr[:2],[*tr[2][0],tr[2][1]])
        assert np.array_equal(bs['paid_notice']>=3,before['notice_mask'])
        for k in K:
            t=k+'_';ix=bs[t+'selection'];x=bs[t+'core'][ix];h=bs[t+'h1'][ix];e=bs[t+'early'][ix];g=before['goal'][ix];n=len(e);u=np.arange(n)
            base=x[:,35]>0;xx=x[:,:43];assert np.array_equal(e,base^(np.clip(xx[:,-1]+xx@earlyold[t+'contrast_live'],-1,1)>0))
            pub=late[t+'public_t2'];v=frame(pub);z=raw[t+'z'];ns=raw[t+'n'];ac=raw[t+'actual'];keep=z[:,0]
            for row,(jk,early) in enumerate(zip(ix,e)):
                baseline=trace[int(jk),int(early),0];assert baseline[4]==pub[row].tolist()
                for mode in np.flatnonzero(z[row]>=0):
                    ca=0 if mode==pub[row,9]+1 else int(mode);zz,nn,aa,first,obs=trace[int(jk),int(early),ca]
                    assert zz==z[row,mode] and ns[row,mode]==nn and ac[row,mode]==aa and first==baseline[3] and obs==baseline[4]
            outcomes={};alllabels=['keep','pre','post','masked']+(['pre_new','post_new'] if ph!='blind' else [])
            for name in alllabels:
                a=late[t+name]
                if name in ('keep','pre','masked','pre_new'):assert np.array_equal(a,bs[t+name+'_precommit'])
                if name!='keep':
                    role,which=(name.split('_')[0],prior if name.endswith('_new') else live);role='post' if role=='masked' else role
                    gp,ww=which[k,role];f2=v if name.startswith('post') else h+x@gp
                    assert np.array_equal(a,cmd(x,f2,e,g,ww))
                out=z[u,a];gain=yval(keep,out,g);assert int(gain.sum())==done['stats'][k][name]['net'];outcomes[name]=gain
            prior_conflict=bs[t+'prior_counts'];amb=(prior_conflict[:,0]>0)&(prior_conflict[:,2]>0)
            if ph=='practice':
                assert (z>=0).all();Y=yval(keep[:,None],z[:,1:],g[:,None]);pre=bs[t+'pre_issued_frame'];assert np.allclose(pre,h+x@prior[k,'pre'][0])
                st=past[k];st['x'].append(x);st['res'].append(v-h);st['pre'].append(design(x,pre,e,g));st['post'].append(design(x,v,e,g));st['y'].append(Y)
                for ar in A:prior[k,ar]=(fit(st['x'],st['res']),fit(st[ar],st['y']))
                totals['practice/'+k].update(screened=len(amb),screened_conflict=int(amb.sum()),practiced=n,practiced_conflict=int(amb[ix].sum()),could_help=int((Y.max(1)>0).sum()),could_harm=int((Y.min(1)<0).sum()),different_signs=int(((Y.max(1)>0)&(Y.min(1)<0)).sum()),right_gone=int(((pub[:,8]&g)==0).sum()),logical_steps=int((ns.sum(1)-ns[u,pub[:,9]+1]).sum()))
            elif ph=='trial':
                ap=rd(world/f'{j:02}_accept.json')
                for ar in A:
                    diff=int((outcomes[ar+'_new']-outcomes[ar]).sum());assert ap[t+ar]==diff
                    totals['adoption/'+k+'/'+ar].update(trials=1,adopted=int(diff>0),tied=int(diff==0))
                    if diff>0:live[k,ar]=prior[k,ar]
            else:
                fz=nz(world/'frozen.npz')
                for ar in A:
                    for col,vv in zip(('g','w'),live[k,ar]):assert np.allclose(vv,fz[t+ar+'_'+col],rtol=1e-9,atol=1e-9)
                obsflag=(pub[:,8]&g)!=0;fore=h+x@live[k,'post'][0];nom_surprise=(fore[:,-4:].argmax(1)!=pub[:,9])
                for scope,mask in [('all',np.ones(n,bool)),('past_conflict',amb[ix]),('no_prior_exact_conflict',~amb[ix]),('goal_flag_up',obsflag),('goal_flag_down',~obsflag),('unexpected_nominal',nom_surprise)]:
                    for arm,ref in [('pre','keep'),('post','keep'),('masked','keep'),('post','pre'),('post','masked')]:
                        aa=late[t+arm];bb=late[t+ref];oa=z[u,aa];ob=z[u,bb];dd=outcomes[arm]-outcomes[ref]
                        rec=dict(eligible=int(mask.sum()),cmd_diff=int(((aa!=bb)&mask).sum()),exec_diff=int(((ac[u,aa]!=ac[u,bb])&mask).sum()),net=int(dd[mask].sum()),better_vs_refscore=int(((dd>0)&mask).sum()),worse_vs_refscore=int(((dd<0)&mask).sum()),goal_restored=int((((oa&g)!=0)&((ob&g)==0)&mask).sum()),goal_lost=int((((oa&g)==0)&((ob&g)!=0)&mask).sum()),only_gains=int(((oa!=ob)&((ob&~oa)==0)&mask).sum()),only_losses=int(((oa!=ob)&((oa&~ob)==0)&mask).sum()),tradeoff=int((((oa&~ob)!=0)&((ob&~oa)!=0)&mask).sum()))
                        totals[f'{scope}/{k}/{arm}-{ref}'].update(rec)
                        if scope=='all':
                            source.append(dict(source=i,k=k,panel=j,method=arm+'-'+ref,**rec))
                            if arm=='post' and ref=='masked':
                                for sign in (1,-1):
                                    rr=np.flatnonzero(np.sign(dd)==sign)
                                    if len(rr) and not any(o['k']==k and o['sign']==sign for o in ex):
                                        l=int(rr[0]);ex.append(dict(k=k,source=i,sign=sign,root=int(roots[ix[l]]),early_request=int(e[l]),goal=int(g[l]),early_forecast_command=int(bb[l]),actual_reached_command=int(aa[l]),actual_executions=[int(ac[l,bb[l]]),int(ac[l,aa[l]])],new_public=pub[l].tolist(),keep_result=int(keep[l]),terminals_predicted_and_actual_frame=[int(ob[l]),int(oa[l])]))
                totals['physical_info/'+k].update(ordinary=done['physical']['opened'],early_reads=int(before[t+'loc_q'].sum()),next_visible=n,history_conflicts=int(amb[ix].sum()),goal_flag_down=int((~obsflag).sum()))
    return dict(totals=totals,sources=source,ex=ex,training=tco,blind=bco)
def main():
    e=rd(R/'exit.json');assert e['complete'];o=R/'report';o.mkdir();sc=[];t=defaultdict(Counter);ex=[];tc=Counter();bc=Counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(one,[(i,str(R),C['waves'],C['blind_panels']) for i in C['sources']]):
            for k,v in r['totals'].items():t[k].update(v)
            sc+=r['sources'];ex+=r['ex'];tc.update(r['training']);bc.update(r['blind'])
    assert tc==Counter(e['training']) and bc==Counter(e['blind'])
    with (o/'by_source_panel.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(sc[0]));w.writeheader();w.writerows(sc)
    save(o/'summary.json',dict(totals=t,training=tc,blind=bc,examples=ex))
if __name__=='__main__':main()
