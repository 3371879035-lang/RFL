"""Stored-only reconstruction. Does not instantiate an arena or an experiment learner."""
from pathlib import Path
import os,sys,json,gzip,csv,argparse
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;K=('U','T');Q=('uniform','inquiry');A=('scalar','joint')
def rd(p):return json.loads(p.read_bytes())
def nz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def save(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def truth(g,b,a):
    ch=[int(bool(a&c))-int(bool(b&c)) for c in (g,3^g)]
    u=-1 if b&~a else int(bool((a&~b)&g))
    return ch,u
V=np.array([[0,0],*[(i,j) for d in range(2) for i in (-1,0,1) for j in (-1,0,1)]],int)
U=np.array([-1 if min(i,j)<0 else int(i>0) for i,j in V]);D=np.r_[0,np.ones(9,int),np.full(9,2,int)]
L=np.eye(3)[U+1].astype('f');LD=np.eye(3)[D];LG=np.eye(3)[V[:,0]+1];LO=np.eye(3)[V[:,1]+1]
AR=[q+'_'+a for q in Q for a in A]
def perms(h):
    d=h@L;return d[...,2]-d[...,0]
def choices(p,nom):
    score=perms(p);score[np.arange(len(p)),nom]=-np.inf;return np.argmax(np.c_[np.zeros(len(p)),score],axis=1)
def ranks(pa,pb,nom):
    a=(pa@L).clip(1e-12);b=(pb@L).clip(1e-12);c=(a+b)/2;v=.5*np.sum(a*np.log(a/c)+b*np.log(b/c),axis=-1)
    v[np.arange(len(a)),nom]=-np.inf;return 1+np.argmax(v,axis=1)
def route_label(a0,a,g):
    z0,p=a0;z,t=a;d=next((i for i,(v,w) in enumerate(zip(p,t)) if v!=w),None)
    (dg,do),u=truth(g,z0,z)
    if d is None:
        assert t==p and z0==z
        return 0
    assert d>=2
    lb=1+(0 if d==2 else 1)*9+3*(dg+1)+do+1
    assert int(U[lb])==u
    return lb
def unpack(obs):
    return np.c_[obs[:,1:8]/6.,(obs[:,8]&1)!=0,(obs[:,8]&2)!=0,np.eye(4)[obs[:,9]]]
def reconstruct(x,states,t):
    z=(x.astype('f')-states[t+'center'])/states[t+'scale']
    def l(z,layer):
        return z@states[t+'proposal_'+layer+'.weight'].T+states[t+'proposal_'+layer+'.bias']
    hd=np.tanh(l(np.tanh(l(z,'hidden.0')),'hidden.2'));lg=l(hd,'out').reshape(-1,4,21)
    def soft(x):
        y=np.exp(x-x.max(-1,keepdims=True));return y/y.sum(-1,keepdims=True)
    p=soft(lg[:,:,:3]);b=soft(lg[:,:,3:].reshape(-1,4,2,9));return np.concatenate((p[:,:,:1],(p[:,:,1:,None]*b).reshape(-1,4,18)),2)
def proper(p,y):
    assert np.max(np.abs(p.sum(1)-1),initial=0)<3e-6
    s=p@L;t=U[y]+1;ii=np.arange(len(y));out=Counter(n=len(y))
    for name,ps,truth0 in [('sign',s,t),('when',p@LD,D[y]),('goal_delta',p@LG,V[y,0]+1),('other_delta',p@LO,V[y,1]+1)]:
        out[name+'_brier']=float(np.square(ps-np.eye(3)[truth0]).sum())
        out[name+'_nll']=float(-np.log(ps[ii,truth0].clip(1e-12)).sum())
        out[name+'_correct']=int((ps.argmax(1)==truth0).sum())
    out['joint_nll']=float(-np.log(p[ii,y].clip(1e-12)).sum())
    out['pred_gain']=float(s[:,2].sum());out['pred_loss']=float(s[:,0].sum());out['actual_gain']=int((t==2).sum());out['actual_loss']=int((t==0).sum())
    return out
def benefit(lab,c,nom):
    val=U[lab];return Counter(roots=len(val),net=int(val.sum()),better=int((val>0).sum()),worse=int((val<0).sum()),ask=int(((c!=0)&(c!=nom+1)).sum()),goal_gain=int((V[lab,0]>0).sum()),goal_loss=int((V[lab,0]<0).sum()),other_gain=int((V[lab,1]>0).sum()),other_loss=int((V[lab,1]<0).sum()),tradeoff=int(((V[lab,0]>0)&(V[lab,1]<0)).sum()),never=int((D[lab]==0).sum()),later=int((D[lab]==2).sum()),immediate=int((D[lab]==1).sum()))
def residual(x,y):
    diff=U[x]-U[y];return dict(roots=len(x),net=int(diff.sum()),better=int((diff>0).sum()),worse=int((diff<0).sum()))
def source(args):
    root,i=args;root=Path(root);world=root/str(i);cfg=rd(root/'start.json')['config'];w=rd(root/'exit.json')['waves']
    frozen=nz(world/'frozen.npz');mem=defaultdict(Counter);examples={};phcost=defaultdict(Counter);sig=set();panel=[];maxerr=0.;warm=rd(world/'warm.json')
    for k in K:mem[k+'/warm'].update(pairs=warm[k]['pairs'])
    for ph,j in [row for h in range(w) for row in [('practice',h),('trial',h)]]+[('blind',h) for h in range(cfg['blind_panels'])]:
        folder=world/f'{j:03}_{ph}';st=rd(folder/'done.json');co=st['physical'];phcost['blind' if ph=='blind' else 'training'].update(co)
        with np.load(folder/'before.npz') as f:rt=f['root'];g0=f['goal'];mask=f['notice_mask']
        es=nz(folder/'early.npz');ss=nz(folder/'predictions.npz');raw=nz(folder/'outcomes.npz');ix=es['sel'];n=len(ix);ids=np.arange(n)
        assert not set(rt)&sig;sig.update(rt);assert np.array_equal(mask,es['paid_notice']>=3)
        traces={}
        with gzip.open(folder/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                l,e,a,z,acts=json.loads(line);key=l,e,a;assert key not in traces;traces[key]=(z,acts)
        assert len(traces)==co['eligible_routes'] and sum(len(acts) for z,acts in traces.values())==co['eligible_route_steps']
        assert co['physical_steps']==co['eligible_route_steps']+co['ordinary_tail_steps']+co['prefix_overhead']
        if ph!='practice':
            tail=nz(folder/'ordinary_tail.npz')['root_z_steps'];assert len(tail)+len(rt)==co['opened'] and tail[:,2].sum()==co['ordinary_tail_steps']
        for k in K:
            t=k+'_';e=es[t+'early'][ix];g=g0[ix];obs=ss[t+'obs'];nom=obs[:,9];Y=raw[t+'label'];Z=raw[t+'z'];length=raw[t+'n']
            for h,l in enumerate(ix):
                key=int(l),int(e[h]);keep=traces[(*key,0)]
                for a in np.flatnonzero(Y[h]>=0):
                    a0=0 if a==nom[h]+1 else int(a);route=traces[(*key,a0)]
                    assert Y[h,a]==route_label(keep,route,int(g[h])) and Z[h,a]==route[0] and length[h,a]==len(route[1])
            opts=np.tile(np.arange(1,5),(n,1));opts=opts[opts!=nom[:,None]+1].reshape(-1,3);uu=opts[ids,(ss[t+'u01']*3).astype(int)]
            coin=ss[t+'coin'];assert np.array_equal(uu,ss[t+'uniform_query']);target=ss[t+'target'];pj=ss[t+'inquiry_joint_p'];ps=ss[t+'inquiry_scalar_p']
            assert np.array_equal(target,ranks(pj,ps,nom))
            qq=np.where(coin<.5,uu,target);assert np.array_equal(qq,ss[t+'inquiry_query']) and np.allclose(ss[t+'sample_prob'],1/6.+.5*(qq==target))
            if ph=='practice':
                mem[k+'/practice_queries'].update(roots=n,different_from_uniform=int((qq!=uu).sum()),targeted_coin=int((coin>=.5).sum()))
                if j:
                    old=ss[t+'olddata_query'];mem[k+'/next_query_shadow'].update(roots=n,rank_diff=int((ss[t+'olddata_target']!=target).sum()),issued_diff=int((old!=qq).sum()))
                for q,ch in [('uniform',uu),('inquiry',qq)]:
                    y=Y[ids,ch];assert (y>=0).all()
                    mem[k+'/practice_cost/'+q].update(pairs=n,steps=int((length[:,0]+length[ids,ch]).sum()),better=int((U[y]>0).sum()),worse=int((U[y]<0).sum()),never=int((D[y]==0).sum()),later=int((D[y]==2).sum()),immediate=int((D[y]==1).sum()))
                continue
            cmds={name[len(t+'c_'):]:value for name,value in ss.items() if name.startswith(t+'c_')}
            for ar in AR:assert np.array_equal(cmds[ar+'_candidate'],choices(ss[t+ar+'_p'],nom))
            for name,c in cmds.items():
                labels=Y[ids,c];assert np.all(labels>=0);b=benefit(labels,c,nom);stat=st['stats'][k][name];assert [b['net'],b['better'],b['worse'],b['ask']]==[stat['net'],stat['better'],stat['worse'],stat['commands']]
                if ph=='blind':
                    mem[k+'/blind/'+name].update(b)
                    panel.append({'source':i,'panel':j,'history':k,'policy':name,**dict(b)})
            if ph=='trial':
                dec=rd(world/f'{j:03}_adoption.json')
                for ar in AR:
                    effect=U[Y[ids,cmds[ar+'_candidate']]]-U[Y[ids,cmds[ar]]];gain=int(effect.sum());assert dec[t+ar]==gain
                    mem[k+'/adopt/'+ar].update(tests=1,accepted=int(gain>0),rejected=int(gain<0),ties=int(gain==0))
                c1=cmds['inquiry_joint_candidate'];c0=cmds['olddata_candidate'];a1=Y[ids,c1];a0=Y[ids,c0];d=U[a1]-U[a0];change=c1!=c0
                assert np.array_equal(c0,choices(ss[t+'olddata_p'],nom))
                mt=mem[k+'/trial_shadow'];mt.update(roots=n,changed=int(change.sum()),better=int((d>0).sum()),worse=int((d<0).sum()),net=int(d.sum()),diff_outcome=int((Z[ids,c1]!=Z[ids,c0]).sum()))
                # Paired forecast comparison on changed-to actions with known factual paths (not uniform).
                for sign in [-1,1]:
                    rows=np.flatnonzero(np.sign(d)==sign);key=k+'/'+str(sign)
                    if len(rows) and key not in examples:
                        h=rows[0];act=int(c1[h] if c1[h] else c0[h]);keyr=int(ix[h]),int(e[h])
                        examples[key]=dict(source=i,wave=j,root=int(rt[ix[h]]),goal=int(g[h]),olddata_command=int(c0[h]),newdata_command=int(c1[h]),look_at_command=act,old_signed_prob=(ss[t+'olddata_p'][h,act-1]@L).tolist(),new_signed_prob=(pj[h,act-1]@L).tolist(),result_keep_old_new=[int(Z[h,a]) for a in (0,c0[h],c1[h])],divergence_for_compared_command=int(D[Y[h,act]]),net_advantage=int(d[h]))
            if ph!='blind':continue
            assert np.array_equal(cmds['audit'],uu);y=Y[ids,uu];assert (y>=0).all()
            vv=unpack(obs);x=np.c_[es[t+'core'],vv,vv*(2*e.astype(int)-1)[:,None],vv*np.where(g==1,1.,-1.)[:,None]]
            for ar in AR:
                pp=ss[t+ar+'_p'];key=t+ar+'_';pc=reconstruct(x,frozen,key);err=float(np.max(abs(pc-pp)));maxerr=max(maxerr,err);assert err<.00005
                if frozen[key+'keep_only']:assert not cmds[ar].any()
                else:
                    sw=dict(frozen);sw.update({nm.replace(key+'live_',key+'proposal_'):v for nm,v in frozen.items() if nm.startswith(key+'live_')});live=reconstruct(x,sw,key);assert np.array_equal(choices(live,nom),cmds[ar])
                mem[k+'/forecast/'+ar].update(proper(pp[ids,uu-1],y))
                c=cmds[ar];mine=Y[ids,c];stay=c==0;good=(U[y]>0)
                mem[k+'/known_alternative/'+ar].update(roots=n,uniform_improvement=int(good.sum()),kept_and_uniform_improved=int((stay&good).sum()),audit_better_than_chosen=int((U[y]>U[mine]).sum()),chosen_better_than_audit=int((U[y]<U[mine]).sum()))
            for q in Q:
                c=cmds[q+'_joint'];r=cmds[q+'_scalar'];a=Y[ids,c];b=Y[ids,r]
                for label,pos in [('both_same',c==r),('joint_moves_only',(c!=0)&(r==0)),('scalar_moves_only',(r!=0)&(c==0)),('both_move_different',(c*r!=0)&(c!=r))]:
                    mem[k+'/action_partition/'+q+'/'+label].update(residual(a[pos],b[pos]))
    return dict(source=i,counts=dict(mem),physical=dict(phcost),frozen_error=maxerr,examples=examples,panel=panel)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();root=E/args.root;cfg=rd(root/'start.json')['config'];done=rd(root/'exit.json');assert done['complete']
    with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as p:rr=list(p.map(source,[(str(root),i) for i in cfg['sources']]))
    total=defaultdict(Counter);tables=[];by={};samples={}
    for r in rr:
        for k,c in r['counts'].items():total[k].update(c)
        by[r['source']]=r['counts'];samples[r['source']]=r['examples'];tables+=r['panel']
    for ph in ('blind','training'):
        counts=Counter()
        for r in rr:counts.update(r['physical'][ph])
        assert dict(counts)==done[ph]
    out=root/'report';out.mkdir()
    with (out/'panels.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tables[0]));w.writeheader();w.writerows(tables)
    save(out/'summary.json',dict(complete=True,waves=done['waves'],physical={k:done[k] for k in ('training','blind')},max_frozen_probability_error=max(r['frozen_error'] for r in rr),counts=dict(total)))
    save(out/'sources.json',by);save(out/'examples.json',samples)
if __name__=='__main__':main()
