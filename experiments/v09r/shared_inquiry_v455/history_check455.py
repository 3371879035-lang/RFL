"""Is the delayed prediction doing more than copying last time? Fit frequency references only on training receipts."""
from report455 import *
def run(out):
    tr=read(out,'train');f=read(out,'field');assert not np.intersect1d(tr['roots'],f['roots']).size
    x=tr['ss'][:,:,0].reshape(-1,K);y=tr['sn'][:,:,1].reshape(-1,K);c=np.zeros((K,S,S),'f8')
    for k in range(K):np.add.at(c[k],(x[:,k],y[:,k]),1.)
    # Jeffreys counts on the marginal; 25 pseudo-observations from its own role marginal on each conditional row.
    m=c.sum(1)+.5;m/=m.sum(1,keepdims=True);trn=(c+S*m[:,None,:])/(c.sum(2,keepdims=True)+S)
    bysign=np.stack([c[:,j::5].sum(1) for j in range(5)],axis=1)
    end=(bysign+S*m[:,None,:])/(bysign.sum(-1,keepdims=True)+S)
    ib=BUDGETS.index(504);q=f['action'][:,ib,6,0,0]-K-1;h=f['obs'][:,ib,6,0];z=f['ret_obs'][:,ib];sd=f['masked_pair'][:,ib]
    n=len(z);u=np.arange(n);ret=3+(f['order'][:,3:]==0).argmax(1)
    pp=f['forecasts'][u,ib,6,ret,q];nn0=f['forecasts'][u,ib,7,ret,q];flow=f['action'][u,ib,6,ret];blind=f['action'][u,ib,7,ret]
    mr=m[q];ft=trn[q,h];fo=end[q,h%5]
    res={}
    for k,sel in [('all',np.ones(n,bool)),('first_external_tie',(h%5)==2),('same_receipt_in_hindsight',h==z),('different_receipt_in_hindsight',h!=z)]:
        if not sel.any():continue
        def ls(p0):return -np.log(p0[u,z].clip(1e-30))[sel]
        res[k]=dict(streams=int(sel.sum()),copy_top1=int((h[sel]==z[sel]).sum()),first_equals_return_fraction=float((h[sel]==z[sel]).mean()),
                    correct_top1={name:int((v.argmax(1)[sel]==z[sel]).sum()) for name,v in [('read',pp),('unread',nn0),('train_marginal',mr),('train_end_only',fo),('train_full_transition',ft)]},
                    nll={name:float(ls(v).mean()) for name,v in [('read',pp),('unread',nn0),('train_marginal',mr),('train_end_only',fo),('train_full_transition',ft)]},
                    reader_better_than_simple_transition_nll=ci(ls(ft)-ls(pp)),read_better_than_unread_nll=ci(ls(nn0)-ls(pp)),
                    return_plan_changed=int(((flow!=blind).any(1)&sel).sum()))
    (out/'history_check.json').write_text(p.enc(dict(reference_training_streams=len(tr['roots']),references='prediction only, not acting policies',groups=res)),encoding='utf8');print(p.enc(res))
if __name__=='__main__':run(Path(sys.argv[1]))
