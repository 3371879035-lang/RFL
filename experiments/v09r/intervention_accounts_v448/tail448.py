"""Post-run attribution of held-out log-loss change to actually observed floored outcomes. No model edits."""
from analyze448 import Cluster, load_data, np, relevant, ROOT, wr, enc, ARMS
def main():
    d=load_data('field',('rt','reserve','check','pred','rev_on'));n=len(d['rt']);ix=np.arange(n)[:,None];hold=d['reserve'];c=np.array([relevant(int(q)) for q in hold]);pa=d['pred'][ix,ARMS.index('parent_account'),c];ch=d['pred'][ix,ARMS.index('proposed_account'),c]
    with np.load(ROOT/'amendment'/'node.npz') as z:dx=z['delta'][hold[:,None],c]
    floor=(pa+dx<=1e-8)&d['rev_on'][:,None,None];y=np.take_along_axis(d['check']//3,c[:,None,:],2);yy=np.stack([(y==k).mean(1) for k in range(6)],-1)
    weights=yy*(np.log(pa.clip(1e-12))-np.log(ch.clip(1e-12)))
    r=Cluster(d['rt']);tot=1000*weights.sum(-1).mean(-1);cl=1000*(weights*floor).sum(-1).mean(-1)
    out=dict(views=n,triggered=int(d['rev_on'].sum()),held_readings=int(y.size),observed_floor_readings=int(np.rint((yy*floor).sum()*y.shape[1])),cases_with_observed_floor=int(((yy*floor).sum((1,2))>0).sum()),field_change_in_log_loss_x1000=r.ci(tot),part_from_floor_x1000=r.ci(cl),rest_x1000=r.ci(tot-cl),interpretation='Positive means worse. The two parts sum pointwise; floor determined directly from parent probability plus learned correction, and only held observations contribute. This is a readback of actual predictions, not evidence of the result of a redesigned model.')
    wr(ROOT/'tail.json',out);print(enc(out))
if __name__=='__main__':main()

