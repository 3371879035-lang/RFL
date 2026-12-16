"""Does a real receipt improve an actionable prediction? Frozen reader, fresh bidder-phase roots, no new simulator calls."""
from report454 import *
@torch.inference_mode()
def run(o):
    from train453 import weights
    z=read(o,'bidder');net=load(o/'ck'/'reader_final.pt',Reader);allp=[]
    for base in range(0,len(z['root']),256):
        ix=slice(base,base+256);h,a,b,q=[tf(z[k][ix]) for k in ('h','x','xb','xo')]
        n=len(h);both=[]
        for role,enc in enumerate((net.enc(h,a,b,a),net.enc(h,a,b,q))):
            ys=[]
            for s in (np.full(n,NO),z['sy'][ix,role,0]):
                ot=net.decode(enc,torch.as_tensor(s,dtype=torch.long)).sigmoid().numpy()
                ys.append(2*(ot[:,:,0]-ot[:,:,1]))
            both.append(ys)
        allp.append(np.asarray(both).transpose(2,0,1,3))
    pred=np.concatenate(allp)
    # Roles nominate either a or b. Keeping F has exactly 0 effect, not the model's arbitrary prediction.
    pred[:,:,:,0]*=(z['a']!=z['F'])[:,None,None];pred[:,:,:,1]*=(z['b']!=z['F'])[:,None,None]
    y=z['gate'][:,0]*z['y'].mean(-1);y=y[:,0]-y[:,1]
    tag=np.column_stack([z['root'],z['k']=='T',z['loc']])
    res={}
    for k,mask in [('distinct',z['a']!=z['b']),('new_and_old_mean_negative',(z['a']>=16)&(z['a']!=z['b'])&(z['prior']<0))]:
        unique,ii=np.unique(tag[mask],axis=0,return_inverse=True);r=unique[:,0];yy=y[mask]
        for role,word in enumerate(['challenger','ordinary']):
            v=pred[mask,role,:,0]-pred[mask,role,:,1];pre,post=v.T
            diff=(pre-yy)**2-(post-yy)**2
            # Within-case candidate means first, then equal roots. Repeats are not independent scientific N.
            avg=lambda t:roots(roots(t,ii),r).mean()
            rdiff=roots(diff,ii);nz=yy!=0
            res[k+':'+word]=dict(rows=len(yy),cases=len(r),roots=len(np.unique(r)),nonzero_comparisons=int(nz.sum()),
                mse_before=float(avg((pre-yy)**2)),mse_read=float(avg((post-yy)**2)),mse_improvement_root_interval=interval(rdiff,r),
                mean_abs_prediction_change=float(avg(np.abs(post-pre))),direction_correct_before_read_counts=[int(np.sum(np.sign(u[nz])==np.sign(yy[nz]))) for u in (pre,post)])
    (o/'reader_transfer.json').write_text(p.enc(res),encoding='utf8');print(p.enc(res))
if __name__=='__main__':run(Path(sys.argv[1]))
