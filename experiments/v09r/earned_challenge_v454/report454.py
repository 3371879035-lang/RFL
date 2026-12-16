"""Paired effects after verifying complete programs; cluster unit is the independent start, not a rollout."""
from model454 import *
import json,sys
def read(o,phase):
    z={}
    for d in sorted(o.glob(phase+'_[0-9][0-9][0-9]')):
        man=p.rd(d/'manifest.json')
        for s in man['shards']:
            file=d/s['file']
            assert p.dig(file)==s['data'] and p.dig(d/f"raw_{s['i']}.jsonl.gz")==s['raw']
            with np.load(file,allow_pickle=False) as a:
                for k in a:z.setdefault(k,[]).append(a[k])
    return {k:np.concatenate(v) for k,v in z.items()}
def roots(x,root):
    u,ii,n=np.unique(root,return_inverse=True,return_counts=True)
    out=np.zeros((len(u),)+x.shape[1:]);np.add.at(out,ii,x)
    return out/n.reshape((-1,)+(1,)*(x.ndim-1))
def sides(x):return [int((x>0).sum()),int((x==0).sum()),int((x<0).sum())]
def interval(x,r):
    if not len(x):return None
    v=roots(x,r);rng=np.random.default_rng(454121);out=[]
    for j in range(40):out.extend(v[rng.integers(len(v),size=(100,len(v)))].mean(1))
    return [float(v.mean()),*map(float,np.quantile(out,[.025,.975]))]
def report(o):
    z=read(o,'field');r=z['root'];P=z['policy'];F=z['F'];y=z['Y'].astype(float);raw=z['rawY'].astype(float);a=z['self_a']
    half=y.reshape(*y.shape[:-1],2,16).mean(-1);rh=raw.reshape(*raw.shape[:-1],2,16).mean(-1);my=y.mean(-1);mr=raw.mean(-1)
    J=my*(1-P[:,:,4]/BUD);n=len(r);sel=z['under']>0
    arms={};comp={};mask=np.ones(n,bool)
    for i,k in enumerate(ARMS):
        j=sel if i>=10 else mask
        if not j.any():continue
        pol=P[j,i];ff=F[j];me=my[j,i];rawmean=mr[j,i];hh=half[j,i];rh0=rh[j,i];changed=pol[:,2]!=ff
        arms[k]=dict(cases=int(j.sum()),roots=len(np.unique(r[j])),asked=int((pol[:,0]>=0).sum()),nominated=int((pol[:,1]!=ff).sum()),adopted=int(changed.sum()),
              raw_nominee_sign=sides(rawmean[pol[:,1]!=ff]),adopted_sign=sides(me[changed]),adopted_consistent_both_halves=[int(((hh>0).all(1)&changed).sum()),int(((hh<0).all(1)&changed).sum())],raw_consistent_both_halves=[int(((rh0>0).all(1)&(pol[:,1]!=ff)).sum()),int(((rh0<0).all(1)&(pol[:,1]!=ff)).sum())],
              J1000=float(roots(J[j,i],r[j]).mean()*1000),future_effect1000=float(roots(me,r[j]).mean()*1000),mean_steps=float(roots(pol[:,4].astype(float),r[j]).mean()),
              verified_lower_prior=int(((pol[:,1]>=16)&(z['prior'][j,i]<0)).sum()),deployed_lower_prior=int(((pol[:,2]>=16)&(z['prior'][j,i]<0)).sum()),
              verified_beneficial_by_steps={str(t):int((changed&(me>0)&(pol[:,4]<=t)).sum()) for t in [84,168,252]})
    for i,j in [(0,1),(0,2),(0,3),(0,4),(0,7),(0,8),(0,9),(5,6),(10,11),(10,12)]:
        q=sel if i>=10 else mask
        if not q.any():continue
        d=J[q,i]-J[q,j];d0=my[q,i]-my[q,j]
        comp[ARMS[i]+'__'+ARMS[j]]=dict(cases=int(q.sum()),nom_diff=int((P[q,i,1]!=P[q,j,1]).sum()),action_diff=int((P[q,i,2]!=P[q,j,2]).sum()),
                   sign_gain_costed=sides(d),sign_gain_future=sides(d0),J1000_root_interval=interval(d*1000,r[q]),ordinary_effect1000_root_interval=interval(d0*1000,r[q]),mean_steps_delta=float(roots((P[q,i,4]-P[q,j,4]).astype(float),r[q]).mean()))
    mech=dict(bought=int(z['self_type'].astype(bool).sum()),bought_preplans_not_constant=int(((z['self_type']>0)&(z['self_possible']>1)).sum()),forced_preplans_not_constant=int((z['forced_possible']>1).sum()),
              shortlisted_undervalued=int(((a>=16)&(z['chall_mu']<0)).sum()),queries_at_undervalued=int(((a>=16)&(z['chall_mu']<0)&(z['self_type']>0)).sum()),
              bought_changed_nominee_vs_unread=int(((z['self_type']>0)&(P[:,0,1]!=P[:,3,1])).sum()),bought_changed_deployment_vs_unread=int(((z['self_type']>0)&(P[:,0,2]!=P[:,3,2])).sum()),
              under_contexts=int(sel.sum()),under_roots=len(np.unique(r[sel])),same_under_learned_old=int((P[sel,10,1]==P[sel,11,1]).sum()),same_under_learned_random=int((P[sel,10,1]==P[sel,12,1]).sum()),
              old_refused_our_paid_nominee=int(((P[:,0,1]!=P[:,9,1])&(P[:,0,1]!=F)).sum()))
    strata={k:{'n':int((z['k']==k).sum()),'delta_J1000':interval(1000*(J[z['k']==k,0]-J[z['k']==k,1]),r[z['k']==k])} for k in np.unique(z['k'])}
    tr={}
    for phase in ('reader','bidder'):
        info=p.rd(o/(phase+'_done.json'));zz=read(o,phase);j=(zz['a']>=16)&(zz['prior']<0)
        sig=zz['y'][:,0].sum(1);half0=zz['y'][:,0].reshape(-1,2,8).sum(-1);g=zz['gate'][:,:,0]
        tr[phase]=dict(seconds=info['seconds'],steps=info['steps'],roots=info['roots'],contexts=info['counts']['contexts'],rows=info['rows'],undervalued_new=int(j.sum()),raw_sign_under=sides(sig[j]),under_replicated_gain_with_both_conf=int((j&(half0>0).all(1)&g.all(1)).sum()),
                       physical_program_runs={k:info['counts'][k+'_programs'] for k in ('scout','verify','future')})
    rs=dict(cases=n,roots=len(np.unique(r)),training=tr,arms=arms,comparison=comp,mechanism=mech,strata=strata,field=p.rd(o/'field_done.json'))
    (o/'result.json').write_text(p.enc(rs),encoding='utf8')
    return rs
if __name__=='__main__':
    d=report(Path(sys.argv[1]));print(p.enc(dict(cases=d['cases'],roots=d['roots'],arms={k:round(v['J1000'],3) for k,v in d['arms'].items()},mechanism=d['mechanism'])))
