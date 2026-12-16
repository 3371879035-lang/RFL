"""Fresh, paired physical test of probability correction, sharing the unchanged whole-action head."""
from world448 import *
from learner448 import Planner
from amend448 import Amendment
from odds448 import reweight
import hashlib
PH='odds_field';START[PH]=5570448000000;WINS[PH]=3
def ah(x):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
def job(i):
    o=ROOT/PH;ct=Counter();rows=[];net=Planner('round_b');base=Planner('basis');am=Amendment();lk=rd(ROOT/'odds'/'lock.json')
    assert dig(ROOT/'odds'/'ratio.npz')==lk['data']
    with np.load(ROOT/'odds'/'ratio.npz') as z:coef=z['coef']
    rng=np.random.default_rng(4486311+2179*i);tools=old.tools447()
    with gzip.open(o/('raw_%d.jsonl.gz'%i),'xt',encoding='utf8',compresslevel=1) as handle:
        def note(k,v):handle.write(enc([k,v])+'\n')
        for src,worlds in cases(i,PH,o,ct):
            note('case',src);pairs,comm=old.inherited(src,worlds,tools,note,ct)
            for b,(j,lan) in enumerate(pairs):
                v=lan[1];note('entry',[b,admission(v)])
                if not v['g']:continue
                ct['eligible']+=1;F=int(v['F']);h=net.context(v['X'],F);H=base.context(v['X'],F);hold=int(rng.choice(EDGE))
                q,c=net.choose(h,hold,'design',rng);assert q!=hold
                book=[];noms=[];trigs=[];valid=relevant(hold)
                for s in range(18):
                    wp,_=base.update(H,q,c,s);p=base.reserve(H,wp,hold);on,po,nom=am.update(base,H,q,c,s,wp,hold)
                    pn=reweight(p,coef[hold],lk['eta']) if on else p
                    book.append(np.stack([p[valid],po[valid],pn[valid]]));noms.append(nom);trigs.append(on)
                hashes=[ah(a) for a in book];note('pre',[b,q,c,hold,net.sign(h,q,c),hashes,noms,trigs])
                pair=obs(j,100,P[q]);note('paid',pair);s=int(witness(pair,src['r'],src['g'],[q])[0,c]);pred=book[s];nom=noms[s];note('read',[s,nom,pred]);ct['probe_steps']+=costs(pair)
                assert ah(pred)==hashes[s]
                ds=[];wcost=0
                if nom!=F:
                    for t in (130,131,132):
                        z=obs(j,t,(F,nom));note('whole',z);y=effect(z,src['g']);ds.append(y[nom]-y[F]);wcost+=costs(z)
                fin=int(nom if sum(ds)>0 else F);note('sealed',[b,F,nom,fin,ds]);ct['whole_gate_steps']+=wcost
                chk=[]
                for t in (170,171,172,173):
                    z=obs(j,t,P[hold]);note('reserved',z);chk.append(witness(z,src['r'],src['g'],[hold])[0,valid]//3);ct['reserved_steps']+=costs(z)
                floor=(pred[0]+am.delta[hold][valid]<=1e-8)&trigs[s]
                rows.append(dict(rt=src['root'],br=b,held=hold,q=q,c=c,s=s,p=pred,y=chk,on=trigs[s],floored=floor,F=F,nom=nom,fin=fin,fee=costs(pair)+wcost))
            note('end',src['root'])
    return store_shard(o,i,ct,rows)
if __name__=='__main__':
    start(PH,['CALIBRATION.md','odds448.py','replicate448.py','score_replicate448.py','odds/lock.json','basis/lock.json','round_b/lock.json','amendment/lock.json'])
    with ProcessPoolExecutor(8) as ex:sh=list(ex.map(job,range(8)))
    done(PH,sh)

