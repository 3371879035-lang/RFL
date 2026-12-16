from read377 import *
def pieces(p):
    """p over one never atom and nine correlated changes for each of the two diverged paths."""
    p=p.astype(np.float64);n=p.shape[0];a=p.shape[1];j=p[:,:,1:].reshape(n,a,2,9);mass=j.sum(-1)
    w=(j@U[1:10])/mass
    return np.concatenate((p[:,:,:1],mass),2),np.concatenate((np.zeros((n,a,1)),w),2)
def choose_value(v,nom):
    vv=v.copy();vv[np.arange(len(v)),nom]=-np.inf
    return np.argmax(np.c_[np.zeros(len(v)),vv],axis=1)
def chosen(v,cmd):
    return np.c_[np.zeros(len(v)),v][np.arange(len(v)),cmd]
def trial(counters,examples,world,i,k,j,p,s,early,y,z,root):
    t=k+'_';p1=p[t+'inquiry_joint_p'];p0=p[t+'olddata_p'];m0,w0=pieces(p0);m1,w1=pieces(p1);nom=p[t+'obs'][:,9]
    v0=(m0*w0).sum(2);v1=(m1*w1).sum(2);v10=(m1*w0).sum(2);v01=(m0*w1).sum(2)
    a0=p[t+'c_olddata_candidate'];a1=p[t+'c_inquiry_joint_candidate']
    assert np.array_equal(choose_value(v0,nom),a0) and np.array_equal(choose_value(v1,nom),a1)
    tim=((m1-m0)*(w1+w0)/2).sum(2);con=((m1+m0)*(w1-w0)/2).sum(2)
    assert np.allclose(v1-v0,tim+con,atol=1e-10)
    tcredit=chosen(tim,a1)-chosen(tim,a0);ccredit=chosen(con,a1)-chosen(con,a0);oldmargin=chosen(v0,a1)-chosen(v0,a0);newmargin=chosen(v1,a1)-chosen(v1,a0)
    assert np.allclose(newmargin-oldmargin,tcredit+ccredit,atol=1e-10)
    sel=a0!=a1
    assert np.all(oldmargin[sel]<1e-7) and np.all(newmargin[sel]>-1e-7)
    tm=choose_value(v10,nom)==a1;om=choose_value(v01,nom)==a1;rr=np.arange(len(a1));ef=U[y[rr,a1]]-U[y[rr,a0]]
    for name,bit in [('all',sel),('only_timing',sel&tm&~om),('only_conditional',sel&~tm&om),('either_alone',sel&om&tm),('neither_alone',sel&~om&~tm)]:
        c=counters[k+'/factor/'+name];c.update(n=int(bit.sum()),timing_margin_delta=float(tcredit[bit].sum()),consequence_margin_delta=float(ccredit[bit].sum()),both_margin_delta=float((newmargin-oldmargin)[bit].sum()),timing_larger=int((np.abs(tcredit[bit])>np.abs(ccredit[bit])).sum()),observable_plus=int((ef[bit]>0).sum()),observable_minus=int((ef[bit]<0).sum()),net=int(ef[bit].sum()))
    for sign in (-1,1):
        key=k+'/'+str(sign)
        if key not in examples:
            h=np.flatnonzero(sel&(np.sign(ef)==sign))
            if len(h):
                h=int(h[0]);examples[key]=dict(source=i,wave=j,root=int(root[h]),goal=int(s[h]),t1=int(early[h]),actual_paired_commands=[int(a0[h]),int(a1[h])],time_only_command=int(choose_value(v10,nom)[h]),conditional_only_command=int(choose_value(v01,nom)[h]),signed_old_new_margin=[float(oldmargin[h]),float(newmargin[h])],forecast_margin_change_from_timing=float(tcredit[h]),forecast_margin_change_from_conditional=float(ccredit[h]),result_keep_old_new=[int(z[h,act]) for act in (0,a0[h],a1[h])],actual_net_change=int(ef[h]))
def calib(c,p,y,mask):
    if not mask.any():return
    p=p[mask]@L;y=U[y[mask]];c.update(n=len(y),pred_gain=float(p[:,2].sum()),pred_harm=float(p[:,0].sum()),pred_net=float((p[:,2]-p[:,0]).sum()),gain=int((y>0).sum()),harm=int((y<0).sum()),net=int(y.sum()))
def work(item):
    path,i=item;world=Path(path)/str(i);w=rd(Path(path)/'exit.json')['waves'];cfg=rd(Path(path)/'start.json')['config'];cnt=defaultdict(Counter);examples={};frozen=nz(world/'frozen.npz')
    for j in range(w):
        d=world/f'{j:03}_trial';p=nz(d/'predictions.npz');raw=nz(d/'outcomes.npz');es=nz(d/'early.npz')
        with np.load(d/'before.npz') as f:root=f['root'][es['sel']];g=f['goal'][es['sel']]
        for k in K:
            t=k+'_';trial(cnt,examples,world,i,k,j,p,g,es[t+'early'][es['sel']],raw[t+'label'],raw[t+'z'],root)
    for j in range(cfg['blind_panels']):
        d=world/f'{j:03}_blind';p=nz(d/'predictions.npz');raw=nz(d/'outcomes.npz');es=nz(d/'early.npz')
        with np.load(d/'before.npz') as f:g=f['goal'][es['sel']]
        for k in K:
            t=k+'_';v=unpack(p[t+'obs']);nom=p[t+'obs'][:,9];e=es[t+'early'][es['sel']];x=np.c_[es[t+'core'],v,v*(2*e.astype(int)-1)[:,None],v*np.where(g==1,1.,-1.)[:,None]]
            y=raw[t+'label'];n=len(y);ii=np.arange(n);audit=p[t+'audit']
            for ar in AR:
                key=t+ar+'_';pp=p[key+'p']
                for prod in ('proposal','live'):
                    cmd=p[t+'c_'+ar+('_candidate' if prod=='proposal' else '')];asked=(cmd!=0)&(cmd!=nom+1)
                    if prod=='live':
                        if frozen[key+'keep_only']:
                            assert not asked.any()
                            continue
                        sw=dict(frozen);sw.update({nm.replace(key+'live_',key+'proposal_'):vv for nm,vv in frozen.items() if nm.startswith(key+'live_')});pp=reconstruct(x,sw,key)
                    else:pp=p[key+'p']
                    prefix=k+'/calibration/'+ar+'/'+prod+'/'
                    calib(cnt[prefix+'issued'],pp[ii,np.maximum(cmd-1,0)],y[ii,cmd],asked)
                    calib(cnt[prefix+'audit'],pp[ii,audit-1],y[ii,audit],np.ones(n,bool))
    return i,dict(cnt),examples
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();base=E/args.root;cfg=rd(base/'start.json')['config'];assert rd(base/'exit.json')['complete']
    with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as ex: data=list(ex.map(work,[(str(base),i) for i in cfg['sources']]))
    agg=defaultdict(Counter);examples={};src={}
    for i,by,eg in data:
        for k,v in by.items():agg[k].update(v)
        src[i]=by;examples[i]=eg
    save(base/'report/factor.json',dict(counts=dict(agg),examples=examples,sources=src))
if __name__=='__main__':main()
