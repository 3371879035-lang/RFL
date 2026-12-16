"""Lossless readback of V450's completed blind receipts; no rollout or fit."""
from run450 import HERE, Path, BUD, np, rd, wr, dig, ci
from arena449 import dy, price, unpack, gzip
import argparse, json

def audit(root,shard,arms):
    win,i=shard['win'],shard['i'];ra=root/f'raw_{win}_{i}.jsonl.gz';da=root/shard['name']
    assert dig(ra)==shard['raw'] and dig(da)==shard['data']
    with np.load(da,allow_pickle=False) as d:z={k:d[k] for k in d}
    ix=0;active=False;f0=[];pairs=0
    with gzip.open(ra,'rt',encoding='utf8') as fh:
        for ln in fh:
            tag,x=json.loads(ln)
            if tag=='source' and isinstance(x,dict):src=x
            elif tag=='public':
                assert not active
                b,F,_,_,legal=x
                assert z['rt'][ix]==src['root'] and z['b'][ix]==b and z['F'][ix]==F
                receipt={};asks={};scout={k:[] for k in arms};nom={};seal={};g={};yy=[];active=True
            elif not active:continue
            elif tag=='choose':
                k,h,q,a,v=x
                if h==0:g[k]=v
            elif tag=='ask':
                k,t,q,route,c,before=x
                assert legal[q] and F!=q and c==sum(u[1] for u in scout[k]) and t==100+len(scout[k])
                asks[k,t,q]=route
            elif tag=='receipt':
                t,q,p=x;rf,rr=unpack(p)
                assert set(rr)=={q,F} and (t,q) not in receipt
                receipt[t,q]=(int(dy(rf,rr,src['g'],F,q)),int(price(rf,rr,F,q)))
                pairs+=1
            elif tag=='read':
                k,t,a,rd_d,sym,fee,n,ab=x
                route=asks.pop((k,t,a));d,c=receipt[t,a];assert fee==c
                if route=='unread':assert rd_d is None and sym is None and n==ab
                else:assert rd_d==d and sym%5==d+2
                scout[k].append((d,c,int(n!=ab)))
            elif tag=='nominate':
                k,a,c,seq=x
                assert not asks and len(scout[k])==len(seq) and sum(u[1] for u in scout[k])==c
                nom[k]=(a,c)
            elif tag=='seal':
                k,n,a,c0,c,ds=x
                assert nom[k]==(n,c0) and c<=BUD and (n==F)==(not ds)
                rs=[receipt[130+j,n] for j in range(len(ds))]
                assert [d for d,_ in rs]==ds and c0+sum(fee for _,fee in rs)==c
                assert a==(n if sum(ds)>0 else F)
                rr=scout[k];seal[k]=(n,a,c,len(rr),len(ds),sum(v[2] for v in rr),sum(v[0]!=0 for v in rr),c0)
            elif tag=='apply':
                t,p=x
                assert set(seal)==set(arms) and t==270+len(yy)
                rf,rr=unpack(p)
                yy.append([dy(rf,rr,src['g'],F,seal[k][1]) for k in arms])
            elif tag=='end_case':
                assert len(yy)==32
                np.testing.assert_array_equal(z['Y'][ix],np.asarray(yy).T)
                np.testing.assert_array_equal(z['result'][ix],[seal[k] for k in arms])
                f0.append([g.get(k,0) for k in arms]);ix+=1;active=False
    assert ix==len(z.get('rt',[])) and pairs==shard['counts'].get('unique_paid_pairs',0)
    return z,np.array(f0),pairs

def mechanism(src,done):
    records=[(src/'blind',rd(src/'blind'/'window_0.json'))]+[(d,rd(d/'window.json')) for d in sorted(done.glob('window_??'))]
    report=done/'report';parts=[];g=[];receipts=0;arms=list(rd(report/'result.json')['arms'])
    for p,window in records:
        for s in window:
            if s['arms']:assert s['arms']==arms
            a,b,u=audit(p,s,arms)
            if a:parts.append(a);g.append(b)
            receipts+=u
    d={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    g=np.concatenate(g);v=d['result'];y=d['Y'].mean(-1);cc=v[:,:,2]
    z=1000*y*(1-cc/BUD);plain=arms.index('no_extra');rt=d['rt'];groups=d['group']
    snapshots={}
    for i,k in enumerate(arms):
        if not (k.startswith('self_') or k in ('v449','ordinary_h14','same_count')):continue
        used=v[:,i,3]>0;dv=z[:,i]-z[:,plain]
        move=(v[:,i,1]!=v[:,plain,1])&used
        snapshots[k]=dict(bought_first=int(used.sum()),bought_second=int((v[:,i,3]==2).sum()),
                         predicted_gain_x1000=ci(1000*g[used,i],rt[used],groups[used]) if used.any() else None,
                         realised_gain_vs_direct_x1000=ci(dv[used],rt[used],groups[used]) if used.any() else None,
                         further_paid_steps=ci(cc[used,i]-cc[used,plain],rt[used],groups[used]) if used.any() else None,
                         different_final_act=int(move.sum()),
                         final_later_gain_tie_loss_among_act_changes=[int(sum(move&u)) for u in (y[:,i]>y[:,plain],y[:,i]==y[:,plain],y[:,i]<y[:,plain])],
                         costed_gain_tie_loss_among_buyers=[int(sum(used&u)) for u in (dv>0,dv==0,dv<0)])
    ref=arms.index('self_h14')
    timing={}
    for k in ('v449','self_h03_5','self_h07','self_h10_5','ordinary_h14','same_count','no_extra','terminal_only'):
        i=arms.index(k);win=(v[:,ref,1]!=v[:,i,1]);dy0=y[:,ref]-y[:,i];df=cc[:,ref]-cc[:,i]
        timing[k]=dict(area_x1000=ci(z[:,ref]-z[:,i],rt,groups), fee=ci(df,rt,groups),
                       action_component_x1000=ci(1000*dy0*(1-cc[:,ref]/BUD),rt,groups),
                       practice_cost_component_x1000=ci(-1000*y[:,i]*df/BUD,rt,groups),
                       final_better_tie_worse_among_differences=[int(sum(win&u)) for u in (dy0>0,dy0==0,dy0<0)])
    view=dict(scope='Readback only; buyer subgroup uses the same cases for direct comparator, not a new independent sample.',
              cases=len(rt),roots=len(set(rt)),windows=len(records),verified_paid_receipts=receipts,snapshots=snapshots,
              final_minus_reference=timing)
    wr(report/'readback.json',view);print(json.dumps(view,ensure_ascii=False,separators=(',',':')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('blind',type=Path);a=p.parse_args()
    mechanism(a.source,a.blind)
