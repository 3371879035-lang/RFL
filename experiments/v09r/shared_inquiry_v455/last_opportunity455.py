from world455 import *
from learn455 import embedding
from train453 import data,cat
from report455 import ci,signs
from concurrent.futures import ProcessPoolExecutor
import time,sys
@torch.no_grad()
def assay(net,cs,order,log):
    z={k:v[None] for k,v in public(cs,order).items()};e=Env(z,[0],[504],[0],Live(cs),log);em=embedding(net,z,[0]);picked=None
    for tick in range(12):
        st=e.state(tick);v,*_=scores(net,em,st);ac=v.argmax(1);log('base_choice',[tick,e.b.copy(),ac])
        if tick>=10 and st[3][0,1] and ac[0]==0:
            assert picked is None;picked=[tick,int(np.argmax(v[0,1:K+1])),int(e.b[0]),v[0,1:K+1].tolist()]
            log('alternative_before_results',picked)
        e.advance(tick,ac,st[3])
    c=cs[order[-1]];out=dict(roots=z['roots'][0],eligible=picked is not None,order=order,main_cost=int(504-e.b[0]),stage=-1,candidates=np.full(2,-1,'i2'),fee=np.zeros(2,'i2'),sum4=np.zeros(2,'i2'),rawy=np.zeros((2,32),'i1'))
    if picked is not None:
        tick,q,bal,_=picked
        assert e.deps[0,-1]<0 and e.b[0]==bal
        aa=[c.ids[q],c.ids[0]];vs=[c.observe('verify',1,a) for a in aa];gg=np.array([sum(s%5-2) for s,fee in vs],'i2');fee=np.array([sum(f) for s,f in vs],'i2');assert np.all(fee<=bal)
        log('alternative_sealed',[c.root,aa,gg,fee,c.F]);base=c.future(1,c.F,True);assert not base.any()
        out.update(stage=tick-10,candidates=np.array(aa,'i2'),fee=fee,sum4=gg,rawy=np.stack([c.future(1,a,True) for a in aa]))
    return out
def one(args):
    i,win,out,cp=args;d=Path(out);BASES['slack_field']=91000000000000;ct=Counter();src=Source(i,win,'slack_field',d);net=load(cp);rng=np.random.default_rng(SEED+59009+i*383+win*9941);raw=d/f'raw_{i}.jsonl.gz';rows=[];cs=[];seen=set()
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,v):f.write(p.enc([k,v])+'\n')
        for s,boards in src.cases(win,16,ct,float('inf')):
            if s['root'] in seen:continue
            log('source',s);pairs,_=p.old.inherited(s,boards,src.stuff,log,ct)
            for j0,(j,line) in enumerate(pairs):
                vv=line[1]
                if not vv['g']:continue
                bun=w.open_case(j,s,vv,log,ct)
                if bun is None:continue
                cs.append(Case(bun,s,j0,log));seen.add(s['root']);break
            if len(cs)==3:
                order=np.r_[np.arange(3),rng.permutation(3)].astype('i2');log('stream',[len(rows),[c.root for c in cs],order]);rows.append(assay(net,cs,order,log));log('end_stream',len(rows)-1);cs=[]
    file=d/f'data_{i}.npz';np.savez_compressed(file,**({k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}))
    return dict(i=i,rows=len(rows),counts=dict(ct),file=file.name,data=p.dig(file),raw=p.dig(raw))
def run(out):
    out.mkdir();cp=HERE/'run_45m_20261210'/'ck'/'self_final.pt';p.wr(out/'contract.json',dict(frozen=p.dig(cp),protocol=p.dig(HERE/'LAST_OPPORTUNITY.md'),source=p.dig(HERE/'last_opportunity455.py'),windows=6,shards=8,start=91000000000000));allz=[];start=time.monotonic()
    with ProcessPoolExecutor(8) as pool:
        for win in range(6):
            d=out/f'w{win:03}';(d/'world').mkdir(parents=True);rec=list(pool.map(one,[(i,win,str(d),str(cp)) for i in range(8)]))
            p.wr(d/'manifest.json',dict(shards=rec));allz.append(data(d,rec));print('completed',win+1,flush=True)
    z=cat(allz);j=z['eligible'];sg=z['sum4'][j];raw=z['rawy'][j].mean(-1);yy=raw*(sg>0);assert len(np.unique(z['roots']))==z['roots'].size
    rs=dict(streams=len(j),roots=z['roots'].size,eligible=int(j.sum()),before_probe=int((z['stage']==0).sum()),after_probe=int((z['stage']==1).sum()),same_pick=int((z['candidates'][j,0]==z['candidates'][j,1]).sum()),elapsed=time.monotonic()-start,
            branches={k:dict(confirmed=int((sg[:,i]>0).sum()),raw_sign=signs(raw[:,i]),adopted_sign=signs(yy[sg[:,i]>0,i]),mean_extra_steps=float(z['fee'][j,i].mean()),
                  effect_vs_stopping1000=ci(yy[:,i]*1000),whole_stream_effect_vs_stopping1000=ci(np.where(j,z['rawy'][:,i].mean(-1)*(z['sum4'][:,i]>0),0)*1000/6)) for i,k in enumerate(['highest','ordinary'])})
    p.wr(out/'result.json',rs);print(p.enc(rs))
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
