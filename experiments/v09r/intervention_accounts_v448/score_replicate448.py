"""Readback only. Check the sealed forecast against actual purchases, whole gates, and undelivered tests."""
from replicate448 import *
from analyze448 import Cluster
def worker(sh):
    o=ROOT/PH;i=sh['i'];raw=o/('raw_%d.jsonl.gz'%i);npz=o/('batch_%d.npz'%i)
    assert sh['raw']==dig(raw) and sh['data']==dig(npz)
    with np.load(npz) as data:z={k:data[k] for k in data}
    idx=-1;stage=0;he=0
    with gzip.open(raw,'rb') as f:
        for line in f:
            if not line.startswith((b'["case",',b'["pre",',b'["paid",',b'["read",',b'["whole",',b'["sealed",',b'["reserved",')):continue
            what,x=json.loads(line)
            if what=='case':assert stage==0;src=x
            elif what=='pre':
                assert stage==0;idx+=1;b,q,c,held,sg,hs,noms,tg=x
                assert q!=held and z['rt'][idx]==src['root'] and z['held'][idx]==held and z['br'][idx]==b;stage=1
            elif what=='paid' and stage==1:
                assert x['t']==100 and set(map(int,x['ctrl']))==set(P[q]);s=int(witness(x,src['r'],src['g'],[q])[0,c]);stage=2
            elif what=='read' and stage==2:
                rs,nom,p=x;assert s==rs==z['s'][idx] and nom==noms[s] and ah(p)==hs[s]==ah(z['p'][idx]) and z['on'][idx]==tg[s];stage=3;ds=[]
            elif what=='whole' and stage==3:
                F=int(z['F'][idx]);assert x['t']==130+len(ds) and set(map(int,x['ctrl']))=={F,nom};v=effect(x,src['g']);ds.append(v[nom]-v[F])
            elif what=='sealed' and stage==3:
                assert x==[b,int(z['F'][idx]),nom,int(z['fin'][idx]),ds] and len(ds)==(3 if x[1]!=nom else 0) and x[3]==(nom if sum(ds)>0 else x[1]);stage=4;he=0
            elif what=='reserved' and stage==4:
                assert x['t']==170+he and set(map(int,x['ctrl']))==set(P[held]);np.testing.assert_array_equal(witness(x,src['r'],src['g'],[held])[0,relevant(held)]//3,z['y'][idx,he]);he+=1
                if he==4:stage=0
    assert stage==0 and idx+1==sh['rows'];return z
def main():
    o=ROOT/PH;st=rd(o/'start.json');done=rd(o/'done.json')
    assert rd(ROOT/'odds'/'lock.json')['utc']<st['utc'];assert all(dig(ROOT/k)==v for k,v in st['files'].items())
    with ProcessPoolExecutor(6) as ex:parts=list(ex.map(worker,done['shards']))
    d={k:np.concatenate([z[k] for z in parts]) for k in parts[0]};rt=d['rt'];S=Cluster(rt);rr=set(rt);seen=set()
    for ph in ('discover','active_a','active_b','field'):
        for sh in rd(ROOT/ph/'done.json')['shards']:
            with np.load(ROOT/ph/('batch_%d.npz'%sh['i'])) as z:seen.update(z['rt'])
    assert not rr&seen
    y=np.stack([(d['y']==k).mean(1) for k in range(6)],-1);ll=[];bs=[]
    for j in range(3):
        p=d['p'][:,j];np.testing.assert_allclose(p.sum(-1),1,rtol=1e-6);ll.append(-(y*np.log(p.clip(1e-12))).sum(-1).mean(-1));bs.append((1+(p*p-2*p*y).sum(-1)).mean(-1))
    table={}
    for h,k,l in [('odds_vs_addition',2,1),('odds_vs_parent',2,0),('addition_vs_parent',1,0)]:
        table[h]={'log_loss_reduction_x1000':S.ci(1000*(ll[l]-ll[k])),'brier_reduction_x1000':S.ci(1000*(bs[l]-bs[k]))}
    cnt=sum((Counter(sh['counts']) for sh in done['shards']),Counter());out=dict(utc=time.time(),counts=cnt,views=len(rt),roots=len(rr),triggered=int(d['on'].sum()),no_training_or_first_field_overlap=True,minutes=(done['utc']-st['utc'])/60,eta=rd(ROOT/'odds'/'lock.json')['eta'],raw_all_branches_read=True,comparison=table,old_observed_floors=int(np.rint(4*(y*d['floored']).sum())),real_deployed_changes_common=int(np.sum(d['F']!=d['fin'])),action_head_unchanged=True)
    wr(ROOT/'calibration_result.json',out);print(enc(out))
if __name__=='__main__':main()

