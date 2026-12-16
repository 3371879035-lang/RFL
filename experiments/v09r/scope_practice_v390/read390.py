"""Rebuild comparisons from actual terminal routes, replay the two forms of learned trust in chronology."""
from pathlib import Path
import sys,os,json,gzip,argparse
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import numpy as np
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent;P=E.parent/'practice_revises_explanation_v389';sys.path[:0]=[str(P),str(E.parent/'contrast_context_v388')]
from learner389 import Trust,design
from model390 import Weight,utility,yof,pick,default
K=('U','T');IN=('active','uniform','global','equal','scalar');ROLES=('inc389','previous389','retained387')+IN+tuple('checked_'+a for a in IN)
def js(p):return json.loads(p.read_bytes())
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def dat(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def readroutes(p):
    with gzip.open(p,'rt',encoding='utf8') as f:return {tuple(ky):(b,len(tr)) for ky,b,tr,rc in map(json.loads,f)}
def scores(c,aa,yy):
    c.update(observed=len(yy),acting=int((aa>=0).sum()),better=int((yy>0).sum()),worse=int((yy<0).sum()),net=int(yy.sum()))
def cross(c,a,b,ya,yb):
    m=a!=b;ds=ya[m]-yb[m];c.update(changes=int(m.sum()),better=int((ds>0).sum()),worse=int((ds<0).sum()),equal=int((ds==0).sum()),net=int(ds.sum()))
def measure(c,pb,rz,go,b,z,v=None):
    # (N,early route,4), (N,early route,4,4) with both endpoints observed. Do not multiply marginals of the two *early* routes.
    n=len(go);yy=yof(b,z,go[:,None]);diff=yy[:,1]-yy[:,0]
    if pb is not None:
        pp=pb[:,:,:,None]*rz;pr=pp.sum(2);idx=np.arange(n)[:,None];side=np.arange(2)[None,:];c['joint_nll']+=float(-np.log(np.maximum(pp[idx,side,b,z],1e-12)).mean(1).sum());eye=np.eye(4)
        for tag,q,obs in [('keep',pb,b),('repair',pr,z)]:
            err=q-eye[obs];c[tag+'_brier']+=float((err**2).sum(-1).mean(1).sum());c[tag+'_delta_sse']+=float(((err[:,1]-err[:,0])**2).sum())
        single=(b[:,1]!=b[:,0])^(z[:,1]!=z[:,0]);bk=(b[:,1]!=b[:,0]);mb=((pb[:,1]-pb[:,0])**2).sum(1);mz=((pr[:,1]-pr[:,0])**2).sum(1)
        c['only_one_endpoint']+=int(single.sum());c['which_predicted_correct']+=int(np.sum(single&((bk&(mb>mz))|(~bk&(mb<mz)))))
        v=np.einsum('nsbz,nbz->ns',pp,utility(go))
    dv=v[:,1]-v[:,0];c['n']+=n;c['level_sse']+=float(((v-yy)**2).mean(1).sum());c['delta_sse']+=float(((dv-diff)**2).sum());c['changed']+=int((diff!=0).sum());c['correct_direction']+=int(np.sum(dv*diff>1e-12));c['wrong_direction']+=int(np.sum(dv*diff< -1e-12));c['changed_sse']+=float(((dv[diff!=0]-diff[diff!=0])**2).sum())
def one(inp):
    r,i,cfg,ok=inp;p=r/str(i);gates={(k,a):Trust(cfg['trust_ridge']) for k in K for a in IN};mix={(k,a,h):Weight(cfg['gate_lr']) for k in K for a in ('active','uniform') for h in ('b','r')};const={(k,a,h):Weight(cfg['gate_lr']) for k in K for a in ('active','uniform') for h in ('b','r')};acc=Counter();ac=defaultdict(Counter);cc=defaultdict(Counter);fg=defaultdict(Counter);events=defaultdict(Counter);cost=defaultdict(Counter);select=js(p/'adopt.json')
    times=[json.loads(s)['seconds'] for s in (r/'waves.jsonl').read_text().splitlines()];wm=defaultdict(Counter)
    for stage,nn in [('practice',ok['waves']),('trial',1),('blind',cfg['blind_panels'])]:
        tr=stage=='practice';held=stage=='blind'
        for j in range(nn):
            root=p/f'{j:03}_{stage}';S=dat(root/'ordinary_before.npz');F=dat(root/'forecasts_before.npz');req=js(root/'tickets_before_terminals.json');Y=dat(root/'actual.npz');memo=js(root/'done.json');raw=readroutes(root/'native_routes.jsonl.gz');bc=memo['cost'];acc['physical_routes']+=len(raw);acc['physical_steps']+=sum(st for vv,st in raw.values());assert len(raw)==bc['physical_terminal_routes'] and sum(st for vv,st in raw.values())==bc['physical_terminal_steps']
            bs=Y['quad_bits'];tix=np.arange(len(req));gg=np.asarray([z['g'] for z in req]);act=np.asarray([z['a'] for z in req]);kb=np.asarray([z['k'] for z in req]);ar=np.asarray([z['arm'] for z in req]);du=np.asarray([z['why']=='boundary' for z in req])
            for m,f in enumerate(req):
                for h,ky in enumerate((tuple(f['ky']),tuple(f['alt']))):
                    assert [raw[ky+(a,)][0] for a in (-1,f['a'])]==bs[m,h].tolist()
                assert sum(raw[tuple(ky)+(a,)][1] for ky in (f['ky'],f['alt']) for a in (-1,f['a']))==Y['quad_steps'][m]
            for k in K:
                t=k+'_';o=S[t+'osel'];g=S[t+'g'];allc={a:S[t+'a_'+a] for a in ROLES};inc=allc['inc389'];ys={};ks=[tuple(q) for q in S[t+'ky'][o]];base=Y[t+'keep_bits'];assert [raw[ky+(-1,)][0] for ky in ks]==base.tolist();gg0=g[o];assert tr or np.array_equal(o,np.arange(len(g)))
                for a,c in allc.items():
                    bits=Y[t+a+'_bits'];bb=[raw[ky+(int(u),)] for ky,u in zip(ks,c[o])];assert [v for v,s0 in bb]==bits.tolist() and [s0 for v,s0 in bb]==Y[t+a+'_steps'].tolist();yy=yof(base,bits,gg0);ys[a]=yy;scores(ac[stage+'/'+k+'/'+a],c[o],yy);assert int(yy.sum())==memo['scores'][k][a]
                for a in IN:
                    v=S[t+'v_'+a];c=pick(v,S[t+'allow']);assert np.array_equal(c,allc[a]);des=design(v,inc,c,g);md=gates[k,a];assert np.array_equal(md.vote(des,c,inc),allc['checked_'+a])
                    if tr:
                        idx=c[o]!=inc[o]
                        if idx.any():md.observe(des[o][idx],(ys[a]-ys['inc389'])[idx])
                if stage=='trial':assert select[k]==(ys['checked_active'].sum()>max(0,ys['inc389'].sum()))
                if held:
                    a='checked_active' if select[k] else 'inc389';scores(ac[stage+'/'+k+'/selected'],allc[a][o],ys[a]);r0=allc['active'][o];c0=inc[o];gate=allc['checked_active'][o];diff=r0!=c0;was=gate==r0;dt=ys['active']-ys['inc389'];rec=wm[k]
                    rec.update(different=int(diff.sum()),accepted=int((diff&was).sum()),accepted_adv=int(dt[diff&was].sum()),rejected_adv=int(dt[diff&~was].sum()),base=int(ys['inc389'].sum()))
                for a,b0 in [('active','uniform'),('active','global'),('active','equal'),('active','scalar'),('checked_active','checked_uniform'),('checked_active','checked_global'),('checked_active','checked_equal'),('checked_active','inc389'),('checked_active','active')]:
                    cross(cc[stage+'/'+k+'/'+a+'>'+b0],allc[a][o],allc[b0][o],ys[a],ys[b0])
                for arm in ('active','uniform') if tr else ('active','uniform','neutral_query','audit'):
                    use=(ar==arm)&(kb==k);A=bs[use];G=gg[use];u=yof(A[:,:,0],A[:,:,1],G[:,None]);ch=u[:,0]!=u[:,1];kp=A[:,0,0]!=A[:,1,0];rp=A[:,0,1]!=A[:,1,1];rec=events[stage+'/'+k+'/'+arm]
                    rec.update(n=int(use.sum()),boundary=int((use&du).sum()),changed=int(ch.sum()),reversed=int((u[:,0]*u[:,1]<0).sum()),keep_only=int((kp&~rp).sum()),repair_only=int((rp&~kp).sum()),both=int((kp&rp).sum()),neither=int((~kp&~rp).sum()),logical_terminal=int(Y['quad_steps'][use].sum()),preview=int(bc.get(t+('active' if arm=='neutral_query' else arm)+'_preview',0)))
                    if arm=='active':
                        rec['diff_neutral']+=sum(not f['neutral_would_ask'] for f in req if f['k']==k and f['arm']==arm)
                    if tr:
                        charge=int(bc[t+arm+'_spent']);assert charge==bc[t+arm+'_fullsteps']+bc[t+arm+'_preview'];s0=cost[k+'/'+arm];s0.update(paid=charge,available=cfg['credit'],questions=int(use.sum()));assert s0['available']>=s0['paid']
                for model in ('active','uniform'):
                    prefix=t+model+'_';ix=F.get(prefix+'ix',np.array([],int))
                    if not len(ix):continue
                    def ext(key0):return F[prefix+key0]
                    cb,cr,wb,wr=map(ext,('cb','cr','wb','wr'));pb,rr=map(ext,('ps','rs'));qb,qz=map(ext,('pb','r'));b=bs[ix,:,0];z=bs[ix,:,1];gq=gg[ix];mb=mix[k,model,'b'];mr=mix[k,model,'r']
                    assert np.allclose(mb(cb),wb,atol=1e-10) and np.allclose(mr(cr),wr,atol=1e-10)
                    assert np.allclose(np.einsum('nse,nseb->nsb',wb,pb),qb) and np.allclose(np.einsum('nse,nsebz->nsbz',wr,rr),qz);assert np.allclose(qb.sum(-1),1) and np.allclose(rr.sum(-1),1,atol=1e-6)
                    v=np.einsum('nsb,nsbz,nbz->ns',qb,qz,utility(gq));assert np.allclose(v,ext('v'),atol=1e-8)
                    phi0=np.zeros_like(cb);phi0[:,:,0]=1.;cb0=const[k,model,'b'];cr0=const[k,model,'r'];w0=cb0(phi0);w1=cr0(phi0)
                    groups=[('own',ar[ix]==model)] if tr else [('audit',ar[ix]=='audit'),('own',ar[ix]==model)]
                    for tag,ma in groups:
                        if not ma.any():continue
                        ln=stage+'/'+k+'/'+model+'/'+tag+'/';q=pb[ma];R=rr[ma];ggm=gq[ma];bb=b[ma];zz=z[ma]
                        for role,bbh,zzh in [('calibrated',qb[ma],qz[ma]),('global',q[:,:,0],R[:,:,0]),('near',q[:,:,1],R[:,:,1]),('wide',q[:,:,2],R[:,:,2]),('equal',q.mean(2),R.mean(2)),('constant',np.einsum('nse,nseb->nsb',w0[ma],q),np.einsum('nse,nsebz->nsbz',w1[ma],R))]:
                            measure(fg[ln+role],bbh,zzh,ggm,bb,zz)
                        measure(fg[ln+'scalar'],None,None,ggm,bb,zz,ext('scalar')[ma])
                        rec=fg[ln+'weights'];rec['sides']+=2*int(ma.sum())
                        for j0,tag0 in enumerate(('global','near','wide')):
                            for name,w in [('keep',wb),('repair',wr)]:rec[name+'_'+tag0]+=float(w[ma,:,j0].sum())
                        if tag=='audit':
                            rec['keep_gate_spread']+=float(abs(wb[ma]-w0[ma]).sum());rec['repair_gate_spread']+=float(abs(wr[ma]-w1[ma]).sum())
                    if tr:
                        ma=ar[ix]==model;li=np.where(ma)[0];I=ix[li];X=S[t+'t'][[req[jj]['l'] for jj in I]];x1=F[k+'_t1'][li];non=np.stack((act[I]!=default(X),act[I]!=default(x1)),1).ravel()
                        def flat(z):return z[li].reshape(len(li)*2,*z.shape[2:])
                        nrow=len(li)*2;row=np.arange(nrow);B=b[li].ravel();Z=z[li].ravel();p0=flat(pb)[row,:,B];pr=flat(rr)[row,:,B,Z];wgt=np.full(nrow,.5)
                        for m,feat,w,like,keep in [(mb,flat(cb),flat(wb),p0,np.ones(nrow,bool)),(mr,flat(cr),flat(wr),pr,non),(cb0,flat(phi0),flat(w0),p0,np.ones(nrow,bool)),(cr0,flat(phi0),flat(w1),pr,non)]:
                            m.observe(feat[keep],w[keep],like[keep],wgt[keep])
    for k,c in wm.items():
        d=c['different'];q=(c['accepted']/d if d else 0);adv=c['accepted_adv']+c['rejected_adv'];c['countmatch_expected']=c['base']+q*adv;c['actual_checked']=c['base']+c['accepted_adv']
    return dict(i=i,actions=ac,compares=cc,forecast=fg,questions=events,spend=cost,trust=wm,physical=acc,adopt=select,constant={k+'_'+a+'_'+h:v.w.tolist() for (k,a,h),v in const.items()})
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');arg=ap.parse_args();r=E/('wire1' if arg.wire else 'run1');end=js(r/'exit.json');assert end['complete'];cfg=js(r/'start.json')['cfg'];d=r/'report';d.mkdir();co=Counter();combined={k:defaultdict(Counter) for k in ('actions','compares','forecast','questions','spend','trust')};ad=Counter()
    with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as ex:
        for v in ex.map(one,[(r,i,cfg,end) for i in cfg['sources']]):
            save(d/f"source_{v['i']}.json",v);co.update(v['physical']);ad.update({k:int(yes) for k,yes in v['adopt'].items()})
            for k,D in combined.items():
                for nm,cc in v[k].items():D[nm].update(cc)
    assert co['physical_routes']==sum(z['physical_terminal_routes'] for z in end['totals'].values()) and co['physical_steps']==sum(z['physical_terminal_steps'] for z in end['totals'].values())
    save(d/'summary.json',dict(**combined,adopted=ad,physical=co,main=end))
if __name__=='__main__':main()
