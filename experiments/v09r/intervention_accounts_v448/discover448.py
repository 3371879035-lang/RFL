from world448 import *
def work(i):
 part='discover';o=ROOT/part;ct=Counter();rows=[];stuff=old.tools447()
 with gzip.open(o/('raw_%d.jsonl.gz'%i),'xt',encoding='utf8',compresslevel=1) as f:
  def note(k,v):f.write(enc([k,v])+'\n')
  for src,boards in cases(i,part,o,ct):
   note('case',src);pairs,common=old.inherited(src,boards,stuff,note,ct)
   for b,(j,lan) in enumerate(pairs):
    v=lan[1];note('base448',[b,admission(v),common]);ct['branches']+=1
    if not v['g']:continue
    zs=[];cs=[];ys=[];dy=[]
    for t in range(100,108):
     p=obs(j,t,range(4));note('factor448',[b,p]);zs.append(witness(p,src['r'],src['g'],range(6)));cs.append([p['ref']['steps']+len(p['ctrl'][a]['sub'])+len(p['ctrl'][bb]['sub']) for a,bb in P]);dy.append(list(effect(p,src['g']).values()));ct['factor_steps']+=costs(p)
    for t in range(200,224):
     p=obs(j,t,range(4));note('application448',[b,p]);ys.append(list(effect(p,src['g']).values()));ct['future_steps']+=costs(p)
    rows.append(dict(rt=src['root'],branch=b,rules=src['r'],X=v['X'],F=v['F'],inc=v['inc'],V=v['V'],Z=zs,C=cs,Y=ys,D=dy));ct['eligible']+=1
   note('end',src['root'])
   if ct['enrolled']%160==0:f.flush();print(i,ct['enrolled'],flush=True)
 return store_shard(o,i,ct,rows)
if __name__=='__main__':
 start('discover',['PROTOCOL.md','world448.py','discover448.py'])
 with ProcessPoolExecutor(8) as e0:arr=list(e0.map(work,range(8)))
 done('discover',arr)

