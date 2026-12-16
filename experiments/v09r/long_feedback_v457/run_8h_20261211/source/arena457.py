"""The V456 actor and native paid trials unchanged. New roots and shared blind stream across frozen snapshots."""
import sys,gzip
from pathlib import Path
from functools import lru_cache
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'discriminating_practice_v456';sys.path.insert(0,str(PREV))
import world456 as w
import model456 as m
import optional456 as o
from world456 import W,np,p,torch,Counter,data,cat,stamp
from optional456 import BR,KEY2
BASES=dict(h8_train=230*10**12,h8_field=270*10**12,wiring8_train=310*10**12,wiring8_field=330*10**12)
W.BASES.update(BASES)
HOURS=(0,2,4,6,8)
READ=('can_self','can_force_read','can_ordinary')
def train_shard(j):
    W.BASES.update(BASES)
    return w.work(j)
@lru_cache(maxsize=1)
def net_cache(paths):
    return tuple(o.loadnets(ck) for ck in paths)
def field_shard(args):
    part,i,win,folder,paths,hh,limit=args
    out=Path(folder);torch.set_num_threads(1);W.BASES.update(BASES)
    src=W.Source(i,win,part,out);nets=net_cache(paths);ct=Counter();seen=set();cs=[];rows=[];raw=out/f'raw_{i}.jsonl.gz'
    with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as f:
        def log(k,z):f.write(p.enc([k,z])+'\n')
        for s,boards in src.cases(win,limit,ct,float('inf')):
            if s['root'] in seen:continue
            log('source',s);pairs,_=p.old.inherited(s,boards,src.stuff,log,ct)
            for ix,(j,line) in enumerate(pairs):
                vv=line[1]
                if not vv['g']:continue
                bun=W.w.open_case(j,s,vv,log,ct)
                if bun is None:continue
                c=W.Case(bun,s,ix,log);old=w.Arena(c,c.E,0,log);alt=None
                if not cs:
                    assert any(j is b for b in boards);other=next(b for b in boards if b is not j)
                    _,rr=c.E.g.trial(100,[c.first]);E=W.w.Expanded(p.Plant(other,s,vv['F']),s,rr[c.F]);assert E.ps==c.E.ps
                    alt=w.Arena(c,E,1,log)
                seen.add(c.root);cs.append((old,alt));break
            if len(cs)!=2:continue
            (old,alt),(B,_)=cs;log('stream',[old.c.root,B.c.root])
            for k,A in enumerate((old,alt)):
                pub=w.context(old,A,B);allact=[];pri=np.zeros((len(nets),len(READ),3),'f4');lik=np.zeros((len(nets),len(READ),3,w.N),'f4')
                for t,net in enumerate(nets):
                    log('frozen_policy_enter',[hh[t],old.c.root,k])
                    def local(tag,rec):
                        if tag=='committed_before_any_question' and rec['arm'] in READ and rec['q']>=0:
                            j0=READ.index(rec['arm']);pri[t,j0]=rec['prior'];lik[t,j0]=rec['prospective']
                        log(tag,rec)
                    # Only pub enters the networks. Separate branch histories; cached native forks charge every arm its own bill.
                    allact.append(o.play(net,pub,A,B,local))
                # Only now read unpurchased probes and the independent ordinary applications.
                labs=w.labels(A,B,True)
                rows.append(dict(roots=np.asarray([A.c.root,B.c.root],'i8'),switch=np.int8(k),prefix=pub['prefix'],
                                 acts=np.stack(allact),pr=pri,lk=lik,**labs))
            cs=[];w.Arena.ref.cache_clear()
    file=out/f'data_{i}.npz';np.savez_compressed(file,**({k:np.stack([r[k] for r in rows]) for k in rows[0]} if rows else {}))
    ct['streams']=len(rows)//2;ct['tail']=len(cs)
    return dict(i=i,file=file.name,rows=len(rows),counts=dict(ct),data=p.dig(file),raw=p.dig(raw))
