from pathlib import Path
import sys,json,csv,argparse,gzip,os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
E=Path(__file__).resolve().parent;P7=E.parent/'consequence_inquiry_v377';sys.path.insert(0,str(P7))
from read377 import rd,nz,save,np,Counter,defaultdict,ProcessPoolExecutor,L,U,unpack,reconstruct
from scipy.special import softmax
K=('U','T');Q=('uniform','matched')
def forecast(pb,m,nom,g,th):
    ix=np.arange(len(g));p=pb@L;v=p[:,:,2]-p[:,:,0];v[ix,nom]=-np.inf;sel=v[ix,m-1].copy();v[ix,m-1]=-np.inf
    sub=p[ix,m-1];t=pb[ix,m-1];x=np.c_[np.ones(len(g)),sub[:,2],sub[:,0],t[:,1:10].sum(1),t[:,10:].sum(1),sel-v.max(1),g==1,np.eye(4)[m-1]]
    base=np.log(np.maximum(sub.astype(float),1e-12));return x,base,softmax(base+x@th,axis=-1)
def gradient(table,w,reg):
    if not table:return float(np.abs(w).max())
    x=np.concatenate([r[0] for r in table]);log=np.concatenate([r[1] for r in table]);y=np.concatenate([r[2] for r in table]);p=softmax(log+x@w,axis=1);return float(np.abs(x.T@(p-np.eye(3)[y+1])+reg*w).max())
def sign(z0,z,g):return np.where(z0&~z,-1,(~z0&z&g)!=0).astype(int)
def one(args):
    root,i=args;world=root/str(i);cfg=rd(root/'start.json')['cfg'];sel377=nz(P7/'run1'/str(i)/'frozen.npz');sw=dict(sel377);sw.update({key.replace('_live_','_proposal_'):val for key,val in sel377.items() if '_live_' in key})
    co=defaultdict(Counter);ad=rd(world/'adopt.json');ff=nz(world/'frozen.npz');hist={(k,q):[] for k in K for q in Q};ex={};phco=defaultdict(Counter);me=0.;gr=0.;seen=set();panels=[]
    for ph,j in [('practice',h) for h in range(cfg['waves'])]+[('trial',0)]+[('blind',h) for h in range(cfg['blind_panels'])]:
        d=world/f'{j:02}_{ph}';early=nz(d/'early.npz');s=nz(d/'issued.npz');raw=nz(d/'outcomes.npz');done=rd(d/'done.json');phco['blind' if ph=='blind' else 'training'].update(done['physical'])
        with np.load(d/'before.npz') as f:g=f['goal'][early['sel']];r=f['root'][early['sel']];assert np.array_equal(f['notice_mask'],early['early_paid']>=3);rs=f['root']
        assert not seen&set(rs);seen.update(rs);trace={}
        with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                l,e,a,z,acts=json.loads(line);assert (l,e,a) not in trace;trace[l,e,a]=z,len(acts)
        cost=done['physical'];assert len(trace)==cost['paired_routes'] and sum(n for z,n in trace.values())==cost['route_steps']
        if ph!='practice':
            tail=nz(d/'ordinary_tail.npz')['root_z_steps'];assert len(tail)+len(rs)==cost['opened'] and tail[:,2].sum()==cost['tail_steps']
        ii=np.arange(len(g))
        for k in K:
            t=k+'_';p=s[t+'p'];obs=s[t+'obs'];nom=obs[:,9];e=early[t+'early'];v=unpack(obs);x=np.c_[early[t+'core'],v,v*(2*e.astype(int)-1)[:,None],v*np.where(g==1,1.,-1.)[:,None]]
            p2=reconstruct(x,sw,t+'inquiry_joint_');me=max(me,float(np.abs(p-p2).max()));assert np.allclose(p,p2,atol=2e-6)
            val=p@L;value=val[:,:,2]-val[:,:,0];value[ii,nom]=-np.inf;best=1+value.argmax(1);assert np.array_equal(best,s[t+'best'])
            many=np.tile(np.arange(1,5),(len(g),1));opts=many[many!=nom[:,None]+1].reshape(-1,3);rand=opts[ii,(3*early['lottery']).astype(int)];assert np.array_equal(rand,s[t+'uniform']);base=s[t+'c_base'];assert np.array_equal(base,best*(value[ii,best-1]>0))
            z0=raw[t+'keep'];zb=raw[t+'matched_z'];y=sign(z0,zb,g);keys=list(zip(early['sel'],e));assert np.array_equal(z0,[trace[(*kk,0)][0] for kk in keys])
            if ph!='practice':assert np.array_equal(zb,[trace[(*kk,int(aa))][0] for kk,aa in zip(keys,best)])
            pbs={'base':val[ii,best-1]};nettab=done['stats'][k]['nets']
            for q,cmd in [('uniform',rand),('matched',best)]:
                th=s[t+q+'_theta'];xb,logb,pbest=forecast(p,best,nom,g,th);assert np.allclose(pbest,s[t+q+'_best_p']);pbs[q]=pbest;pb=s[t+q+'_trial_p']
                xx,log,pp=forecast(p,cmd,nom,g,th);assert np.allclose(pb,pp,rtol=2e-5,atol=2e-7);candidate=s[t+'c_'+q+'_candidate'];assert np.array_equal(candidate,best*(pbest[:,2]>pbest[:,0]))
                if ph!='blind':gr=max(gr,gradient(hist[k,q],th,cfg['penalty']))
                if ph=='practice':
                    z=raw[t+q+'_z'];assert np.array_equal(z,[trace[(*kk,int(aa))][0] for kk,aa in zip(keys,cmd)]);yu=sign(z0,z,g);hist[k,q].append((xx,log,yu))
                    co[t+q+'/practice'].update(pairs=len(g),steps=sum(trace[(*kk,0)][1]+trace[(*kk,int(a))][1] for kk,a in zip(keys,cmd)),sampled_model_favorite=int((cmd==best).sum()))
                else:
                    assert np.array_equal(th,ff[t+q]);g1=int((y*((candidate!=0).astype(int)-(base!=0).astype(int))).sum())
                    if ph=='trial':assert ad[t+q]==(g1>0);co[t+q+'/trial'].update(net_change=g1,adopted=int(ad[t+q]),tests=1)
                    else:assert np.array_equal(s[t+'c_'+q],candidate if ad[t+q] else base)
            if ph!='blind':continue
            co[k+'/opportunities'].update(n=len(r),favorite_better=int((y>0).sum()),favorite_worse=int((y<0).sum()),base_kept_but_favorite_better=int(((base==0)&(y>0)).sum()))
            for name,pa in pbs.items():
                pc=co[t+name+'/forecast'];sg=y+1;pc.update(n=len(g),brier=float(np.square(pa-np.eye(3)[sg]).sum()),nll=float(-np.log(pa[ii,sg].clip(1e-12)).sum()),pred_net=float((pa[:,2]-pa[:,0]).sum()),real_net=int(y.sum()))
            for name in ('keep','base','uniform','matched','uniform_candidate','matched_candidate'):
                cmd=s[t+'c_'+name];act=cmd!=0;net=y*act;assert int(net.sum())==nettab[name];prom=act&(base==0);sup=(~act)&(base!=0);foreseer='base' if name in ('base','keep') else name.split('_')[0];pa=pbs[foreseer]
                if name in Q and not ad[t+name]:pa=pbs['base']
                c=Counter(n=len(g),asks=int(act.sum()),gain=int((net>0).sum()),harm=int((net<0).sum()),net=int(net.sum()),promoted=int(prom.sum()),promoted_better=int(((y>0)&prom).sum()),promoted_worse=int(((y<0)&prom).sum()),withheld=int(sup.sum()),withheld_bad=int(((y<0)&sup).sum()),withheld_good=int(((y>0)&sup).sum()),foreseen_issued_net=float((pa[act,2]-pa[act,0]).sum()),missed_proven_improvements=int(((~act)&(y>0)).sum()))
                co[t+name+'/blind'].update(c);panels.append(dict(source=i,panel=j,history=k,rule=name,**dict(c)))
                if name=='matched':
                    for label,mask in [('new_try_helped',prom&(y>0)),('new_try_harmed',prom&(y<0)),('skipped_helpful',sup&(y>0)),('skipped_harmful',sup&(y<0))]:
                        key=k+'/'+label
                        if key not in ex and mask.any():
                            z=int(np.flatnonzero(mask)[0]);ex[key]=dict(source=i,root=int(r[z]),goal=int(g[z]),mode=int(best[z]),base_signed_prob=pbs['base'][z].tolist(),updated_signed_prob=pa[z].tolist(),keep_result=int(z0[z]),mode_result=int(zb[z]))
    return i,dict(co),ex,dict(phco),me,gr,panels
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();r=E/args.root;e=rd(r/'exit.json');cfg=rd(r/'start.json')['cfg'];assert e['complete']
    with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as p:rr=list(p.map(one,[(r,i) for i in cfg['sources']]))
    c=defaultdict(Counter);by={};ex={};pan=[]
    for i,vv,samp,_,_,_,rows in rr:
        for k,z in vv.items():c[k].update(z)
        by[i]=vv;ex[i]=samp;pan+=rows
    for ph in ('training','blind'):
        counter=Counter()
        for row in rr:counter.update(row[3][ph])
        assert counter==Counter(e[ph]) and (set(counter)^set(e[ph])) <= {'early_reads'}
    gr=max(r0[5] for r0 in rr);assert gr<.005,gr
    rep=r/'report';rep.mkdir()
    save(rep/'summary.json',dict(counts=dict(c),max_frozen_error=max(r0[4] for r0 in rr),max_convex_fit_gradient=gr,physical={k:e[k] for k in ('training','blind')}));save(rep/'sources.json',by);save(rep/'examples.json',ex)
    with (rep/'panels.csv').open('x',encoding='utf8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(pan[0]));wr.writeheader();wr.writerows(pan)
if __name__=='__main__':main()
