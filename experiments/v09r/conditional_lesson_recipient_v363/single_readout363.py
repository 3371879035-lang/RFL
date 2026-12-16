"""Secondary measurement: for the SAME paid lesson, can the gate distinguish its helped from its hurt fresh blind receivers? No fitting of scope parameters."""
from analyze363 import *
from scipy.stats import rankdata
from rfl_conditional_lesson_recipient_v363 import evidence
def measure(i):
    setup_cpu();ns={k:weights(FIT/f'{i}_{k}.pt') for k in VIEWS};count=defaultdict(Counter);ex={};bybond=[]
    for b in range(8):
        rx=rd(EV/f'{i}_{b}_blind_inputs.npz');truth=rd(REP/f'{i}_{b}_blind_truth.npz')
        assert np.array_equal(rx['root'],truth['root'])
        ok=rx['ok'];hr=rx['h'][ok];m=rx['m'][ok];y=truth['y'][ok];x=rx['x'][ok]
        for family in I:
            book=rd(EV/f'{i}_{b}_{family}_memory.npz');h,l,dx,yy=book['h'],book['l'],book['x'],book['y']
            for w in range(C['waves']):
                earlier=np.flatnonzero(book['wave']<w);paid=np.flatnonzero(book['wave']==w);W=book['Ws'][w]
                delta=[];ev=[]
                for j in paid:
                    ix=np.r_[earlier,j];ww,_=adapt(h[ix],l[ix],yy[ix],C['online_ridge'])
                    delta.append((ww-W)@V);ev.append(evidence(yy[j:j+1],l[j:j+1],soft(l[j:j+1]+h[j:j+1]@ww))[0])
                ds=hr@np.stack(delta,axis=1);mb=m+hr@(W@V);before=(mb>0).astype(int);raw=(mb[:,None]+ds>0).astype(int)
                imp=(raw-before[:,None])*y[:,None]
                for mode,nn in ns.items():
                    s=gate(nn,mode,x,dx[paid],np.array(ev),mb,ds)
                    modified=(mb[:,None]+2*expit(s)*ds>0).astype(int)
                    impact=(modified-before[:,None])*y[:,None];d=(modified-raw)*y[:,None]
                    for suffix,cs in [('all',np.ones(len(paid),bool)),('true_counterexample',yy[paid]==1)]:
                        q=count[family+mode+'/'+suffix];j0=np.flatnonzero(cs);u=imp[:,cs];p0=impact[:,cs];diff=d[:,cs]
                        q.update(tickets=len(j0),receiver_ticket_readouts=int(u.size),original_help=int((u>0).sum()),original_hurt=int((u<0).sum()),
                            gated_help=int((p0>0).sum()),gated_hurt=int((p0<0).sum()),vs_whole_single_better=int((diff>0).sum()),vs_whole_single_worse=int((diff<0).sum()),
                            changed_relative_to_single=int((modified[:,cs]!=raw[:,cs]).sum()))
                        for j in j0:
                            a=imp[:,j]!=0;labels=imp[a,j]>0;nh=int(labels.sum());nw=len(labels)-nh
                            if not nh or not nw:continue
                            ranks=rankdata(s[a,j]);z=float(ranks[labels].sum()-nh*(nh+1)/2);n=nh*nw
                            q.update(mixed_tickets=1,help_hurt_pairs=n,concordance_ties_half=z,within_ticket_auc_sum=z/n)
                            if mode=='J' and suffix=='true_counterexample' and family not in ex:
                                jj=int(paid[j]);ii0=np.flatnonzero(imp[:,j]>0)[0];ii1=np.flatnonzero(imp[:,j]<0)[0]
                                assert np.allclose(d[:,j],impact[:,j]-imp[:,j])
                                ex[family]=dict(source=i,bout=b,wave=w,paid_root=int(book['root'][jj]),local_sign=int(yy[jj]),eligible=len(mb),
                                    original_help=nh,original_hurt=nw,gated_help=int((impact[:,j]>0).sum()),gated_hurt=int((impact[:,j]<0).sum()),
                                    rows=[dict(root=int(rx['root'][ok][a0]),baseline_flip=bool(before[a0]),original_single_flip=bool(raw[a0,j]),gated_single_flip=bool(modified[a0,j]),
                                        gain=int(imp[a0,j]),weight=float(2*expit(s[a0,j])),initial_consensus_sends=bool(rx['orig'][ok][a0]),
                                        goal=int(rx['goal'][ok][a0]),no_request_state=int(truth['z0'][ok][a0]),request_state=int(truth['z1'][ok][a0])) for a0 in (ii0,ii1)])
    return dict(i=i,counts=count,first_example=ex)
def main():
    assert read(REP/'exit.json')['complete']
    with ProcessPoolExecutor(max_workers=C['workers']) as pool:rows=list(pool.map(measure,C['sources']))
    q=defaultdict(Counter)
    for r in rows:
        for k,v in r['counts'].items():q[k].update(v)
    for v in q.values():
        n=v['mixed_tickets'];v['macro_within_same_ticket_auc']=v['within_ticket_auc_sum']/n if n else None
        n=v['help_hurt_pairs'];v['weighted_within_same_ticket_auc']=v['concordance_ties_half']/n if n else None
    with (E/'same_lesson_diagnostics.json').open('x',encoding='utf8') as f:json.dump(dict(description='Fresh holdout. Read true outcomes for the same receiver under two legal branches; comparing many lessons on the same branch does not give many independent trials. Observer isolated single ticket plus previously paid complete prefix, not an additivity claim about the final policy.',pooled=q,by_source=rows),f,indent=2,allow_nan=False)
    print('verified independent single-case readouts',q['UJ/all']['mixed_tickets'],q['TJ/all']['mixed_tickets'])
if __name__=='__main__':main()
