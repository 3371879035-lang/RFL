from world447 import *
def collect(arg):
 i,ph=arg;o=ROOT/ph;stuff=tools447();rng=np.random.default_rng(4472109+1999*i+77*int(ph=='trial'));ct=Counter();rows=[];raw=o/f'raw_{i}.jsonl.gz'
 if ph=='trial':
  from policy447 import Predictor
  model=Predictor('boot_model')
 with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as ff:
  def note(k,v):ff.write(enc([k,v])+'\n')
  for src,boards in cases447(i,ph,o,ct):
   note('case',src);pairs,bill=inherited(src,boards,stuff,note,ct);info=[]
   for b,(j,lan) in enumerate(pairs):
    for k,v in enumerate(lan):
     if not v['g']:continue
     X=v['X'];best=-1;cert=None;pi=np.full(5,.2)
     if ph=='trial':plan=model.propose(X,v['V']==v['F']);best=plan['chosen'];cert=model.sign(plan);pi[:]=.3/5;pi[best]+=.7
     di=int(rng.choice(5,p=pi));note('own_design',[b,k,di,best,pi,cert]);info.append((b,k,di,best,pi))
   samples=[]
   for b,k,di,best,pi in info:
    j,lan=pairs[b];v=lan[k];I=v['inc'];V=v['V'];t=stamp(50,di,src['r']);p=pairproof(j,t,I,V);z,dy,cost=feature(p,I,V,src['r'],src['g']);note('own_trial',[b,k,di,p]);ct['design_steps']+=cost
    if ph=='trial':
     interim=model.read_first(plan=model.propose(v['X'],V==v['F']),d=di,u=z,y=dy);note('before_normal',[b,k,interim['j'],interim['mu'],interim['forecasts']])
    p=pairproof(j,70,I,V);z2,dy2,c2=feature(p,I,V,src['r'],src['g']);note('own_normal',[b,k,p]);ct['normal_steps']+=c2
    if ph=='trial':
     mu=float(interim['map'][model.symbol(z2,dy2)]);fin=V if mu>0 else I if mu<0 else v['F'];note('practiced_decision',[b,k,fin,mu]);ct['made_new_decision']+=int(fin!=v['F'])
    samples.append(dict(rt=src['root'],b=b,k=k,X=v['X'],d=di,best=best,pi=pi,inc=I,V=V,F=v['F'],a=z,sa=dy,ca=cost,n=z2,sn=dy2,cn=c2))
   for b,(j,lan) in enumerate(pairs):
    group=[v for v in samples if v['b']==b]
    if not group:continue
    vs=tuple(sorted({m for v in group for m in (v['inc'],v['V'])}));ys=[]
    for h in range(24):
     t=150+h;rf,ctrl=j.obs(t,vs);p=dict(t=t,ref=rf,ctrl={v:ctrl[v] for v in vs});note('applications',[b,p]);yy={v:effect(ctrl[v]['bit'],rf['bit'],src['g']) for v in vs};ys.append(yy);ct['app_physical_steps']+=rf['steps']+sum(len(q['sub']) for q in p['ctrl'].values());ct['app_tapes']+=1
    for v in group:v['Y']=np.array([y[v['V']]-y[v['inc']] for y in ys],dtype='i1');rows.append(v)
   note('end',src['root'])
   if ct['enrolled']%120==0:ff.flush();print(ph,i,ct['enrolled'],flush=True)
 dp=o/f'data_{i}.npz';np.savez_compressed(dp,**{k:np.asarray([r[k] for r in rows]) for k in rows[0]});m=dict(i=i,n=len(rows),ct=ct,raw=dig(raw),npz=dig(dp));wr(o/f'exit_{i}.json',m);return m
if __name__=='__main__':
 ph=sys.argv[1];assert ph in ('practice','trial');o=ROOT/ph;o.mkdir();(o/'world').mkdir();files=['world447.py','collect447.py','PROTOCOL.md','MODEL.md']+(['policy447.py','boot_model/lock.json'] if ph=='trial' else []);wr(o/'start.json',dict(utc=time.time(),seed=SEED447,roots=START447,windows=WINDOW447[ph],files={k:dig(ROOT/k) for k in files}))
 with ProcessPoolExecutor(8) as ex:rs=list(ex.map(collect,[(i,ph) for i in range(8)]))
 wr(o/'done.json',dict(utc=time.time(),shards=rs));print(enc([r['n'] for r in rs]),flush=True)
