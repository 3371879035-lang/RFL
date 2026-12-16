"""Read closed native receipts only; rebuild the shared bills, every deployment and ordinary future from raw outcomes."""
from world455 import *
import json,sys
from concurrent.futures import ProcessPoolExecutor
def localcode(rules,F,x,y):
    lvl=0
    for j,(t,src,dst) in enumerate(rules):
        base=(divmod(F,4)[j] if j<2 else src)
        if base==dst or t>=max(len(x['sub']),len(y['sub'])):continue
        lvl=max(lvl,1)
        if t<min(len(x['sub']),len(y['sub'])):
            if x['sub'][t]!=y['sub'][t]:lvl=max(lvl,2)
            if x['tr'][t][2]!=y['tr'][t][2]:lvl=max(lvl,3)
        for u in [t+1,t+2]:
            if (u<len(x['tr']))!=(u<len(y['tr'])) or (u<min(len(x['tr']),len(y['tr'])) and x['tr'][u][0][1:9]!=y['tr'][u][0][1:9]):lvl=4
    return lvl
def shard(arg):
    folder,i=arg
    with np.load(folder/f'data_{i}.npz',allow_pickle=False) as z:data={k:z[k] for k in z}
    use=[0,1,2,3,4,5,6,7,10];arm=np.tile(use,3);bu=np.repeat(BUDGETS,len(use));cnt=Counter();examples=[];info={};goals={};stream=-1;active=False
    with gzip.open(folder/f'raw_{i}.jsonl.gz','rt',encoding='utf8') as f:
        for s in f:
            k,v=json.loads(s)
            if k=='source' and isinstance(v,dict) and 'original' in v:goals[v['root']]=v['g']
            if k=='dossier':info[v['root']]=v
            if k=='stream':
                stream+=1;idx,roots,order=v;assert stream==idx and np.array_equal(roots,data['roots'][idx]);active=True;closed=False
                raw={};key=lambda c,t,a:(roots[c],t,a);ctx=[info[r] for r in roots];sunk=sum(z['spent'] for z in ctx);bank=bu-sunk
                leg=np.broadcast_to(np.array(BUDGETS)[:,None]-sunk,(3,2)).copy();olddep=np.array([[ [z['F'] for z in ctx] for a in [8,9]] for b in BUDGETS])
                ad=np.tile([z['F'] for z in ctx],(len(arm),1));npzPol=data['action'][idx];npzCost=data['cost'][idx];npzDep=data['deps'][idx];idxs=np.arange(len(arm))
                keepFees={};tick=-1
            if not active:continue
            if k=='choice':
                nt,action,before=v
                if tick!=-1 and tick%2:
                    t=tick//2;c=order[t];assert np.array_equal(ad[:,c],npzDep[np.repeat(np.arange(3),len(use)),arm,t])
                    assert np.array_equal(bu-bank,npzCost[np.repeat(np.arange(3),len(use)),arm,t])
                assert not closed and nt==tick+1 and np.array_equal(bank,before)
                tick=nt;act=np.asarray(action);assert np.array_equal(npzPol[np.repeat(np.arange(3),len(use)),arm,tick//2,tick%2],act)
            if k=='purchase':
                tt,typ,rows,cur,sl,before=v;assert not closed and tt==tick and np.array_equal(bank[rows],before)
                assert all(order[tick//2]==d for d in cur) and np.array_equal(act[rows],np.array(sl)+(K+1 if typ=='probe' else 1))
                req=(typ,rows,cur,sl);assert all(bank[j]>=(42 if typ=='probe' else 168) for j in rows)
            if k=='physical':
                r,t,a,(ref,mp,ls)=v;ix=roots.index(r);F=ctx[ix]['F'];f0=ls[mp[str(F)]];f1=ls[mp[str(a)]]
                assert (r,t,a) not in raw
                assert ((t>=270) or t==112)==closed
                def parse(z):return dict(bit=z[0],sub=z[1],tr=z[2])
                rr={F:parse(f0),a:parse(f1)};dy=p.dy(ref,rr,goals[r],F,a);cost=p.price(ref,rr,F,a)
                sym=None
                if a in ctx[ix]['ids']:
                    rules=ctx[ix]['rules'][ctx[ix]['ids'].index(a)];sym=5*localcode(rules,F,rr[F],rr[a])+dy+2
                raw[r,t,a]=[sym,dy,cost];cnt['distinct_native_comparisons']+=1
            if k=='observed':
                tt,typ,rows,ss,fees,after=v;assert (typ,rows)==req[:2];_,_,cur,sl=req;tm=101+10*(tick//2>=3) if typ=='probe' else 130+20*(tick//2>=3)
                for j,c,a,sy,fee in zip(rows,cur,sl,ss,fees):
                    n=ctx[c]['ids'][a]
                    rf=[raw[key(c,tm+y,n)] for y in range(1 if typ=='probe' else 4)]
                    assert np.array_equal([x[0] for x in rf],np.atleast_1d(sy)) and np.array_equal([x[2] for x in rf],np.atleast_1d(fee))
                    bill=sum(x[2] for x in rf);bank[j]-=bill
                    if typ=='verify' and sum(x[1] for x in rf)>0:ad[j,c]=n
                    cnt[typ+'_role_transactions']+=1
                    if typ=='probe':keepFees[j,tick//2]=bill
                assert np.array_equal(bank[rows],after)
            if k=='legacy_receipt':
                ib,tag,t,c,n,fee,left,hist=v;j=0 if tag==ARMS[8] else 1;q,a,partial,ds=hist;F=ctx[c]['F']
                checks=[raw[key(c,130+l,a)] for l in range(len(ds))]
                assert [v[1] for v in checks]==ds and (0 if q<0 else raw[key(c,101,q)][2])+sum(v[2] for v in checks)==fee and leg[ib,j]-fee==left
                assert n==(a if not partial and sum(ds)>0 else F);olddep[ib,j,c]=n;leg[ib,j]=left
                assert BUDGETS[ib]-left==npzCost[ib,j+8,t] and n==npzDep[ib,j+8,t]
            if k=='decisions_closed':
                assert tick==11 and not closed;closed=True;assert np.array_equal(v[0],npzDep) and np.array_equal(v[1],npzCost)
                c=order[-1];assert np.array_equal(ad[:,c],npzDep[np.repeat(np.arange(3),len(use)),arm,-1]) and np.array_equal(bu-bank,npzCost[np.repeat(np.arange(3),len(use)),arm,-1])
                for t in range(3,6):
                    assert np.array_equal(olddep[:,:,order[t]],npzDep[:,8:10,t]);assert np.array_equal(np.array(BUDGETS)[:,None]-leg,npzCost[:,8:10,t])
            if k=='end_stream':
                assert closed and v==idx
                for t,c in enumerate(order):
                    base=270+50*(t>=3)
                    for a in np.unique(npzDep[:,:,t]):
                        ys=[raw[key(c,base+u,int(a))][1] for u in range(32)]
                        assert np.all(data['Y'][idx,:,:,t][npzDep[:,:,t]==a]==np.array(ys))
                rt=order.index(0,3)
                for ib in range(3):
                    q=int(npzPol[ib,6,0,0])-K-1;a=ctx[0]['ids'][q];actual=raw[key(0,112,a)][0];assert actual==data['ret_obs'][idx,ib]
                    for ar in [6,7]:assert np.array_equal(data['forecasts'][idx,ib,ar,rt,q,actual],data['masked_pair'][idx,ib,ar-6])
                    assert keepFees[ib*len(use)+6,0]==keepFees[ib*len(use)+7,0]
                    if ib==1 and not np.array_equal(npzPol[ib,6,rt],npzPol[ib,7,rt]):
                        rd=data['Y'][idx,ib,6].mean(-1);ud=data['Y'][idx,ib,7].mean(-1)
                        examples.append(dict(roots=roots,order=order,A_return_slot=rt,A_original=ctx[0]['F'],local_candidates=ctx[0]['ids'],trial=a,first_symbol=raw[key(0,101,a)][0],
                            bank_before_return=504-int(npzCost[ib,6,rt-1]),return_action_read_unread=npzPol[ib,6:8,rt].tolist(),return_deployed=npzDep[ib,6:8,rt].tolist(),
                            return_effect=[float(rd[rt]),float(ud[rt])],stream_effect=[float(rd.mean()),float(ud.mean())],final_spent=npzCost[ib,6:8,-1].tolist()))
                cnt['streams']+=1;cnt['matched_budget_paths']+=33;cnt['ordinary_outcomes_by_role']+=3*len(ARMS)*6*32
                active=False
    assert cnt['streams']==len(data.get('roots',[]));return cnt,examples
def run(out):
    args=[(d,i) for d in sorted(out.glob('field_[0-9][0-9][0-9]')) for i in range(len(list(d.glob('data_*.npz'))))]
    ct=Counter();ex=[]
    with ProcessPoolExecutor(min(4,len(args))) as pool:
        for c,rec in pool.map(shard,args):ct.update(c);ex.extend(rec)
    (out/'actual_evidence.json').write_text(p.enc(dict(counts=dict(ct),changed_delayed_decisions_504=ex)),encoding='utf8')
    print(dict(ct),'delayed changed examples',len(ex))
if __name__=='__main__':run(Path(sys.argv[1]))
