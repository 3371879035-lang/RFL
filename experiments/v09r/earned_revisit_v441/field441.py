from learner441 import *
METHODS=('active','ordinary','whole_again','pool','fresh','fixed','fixed_same')
def issue(j,t,q,goal,L,base):
 if q<4:
  feat,c,raw=prefix(j,t,q);z=L.codec.token(base,feat,q);return int(z),int(c),raw
 a,b=PAIRS[q-4];raw=pairraw(j,t,a,b);f,u,c=measurements(raw,goal,a,b);return 5*L.codec.token(base,f,b)+u+2,int(c),raw
def prices(L,base,j,t,q,goal,cache):
 key=(t,q)
 if key not in cache:cache[key]=issue(j,t,q,goal,L,base)
 return cache[key]
def field(i):
 L=Library();cfg=rd(W/'fit'/'lock.json');k,rho=cfg['k'],cfg['rho'];o=W/'field';ct=Counter();f=o/f'raw_{i}.jsonl.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=1) as stream:
  def out(tag,arg,flush=False):
   stream.write(enc([tag,arg])+'\n')
   if flush:stream.flush()
  for q,tw in cases(i,'blind',o,ct):
   rt=q['root'];side=source_law(rt);past=tw[side];task=L.task(q['x']);base=task[3];fresh=Expert(task,k);old=fresh;paid=0
   out('case',q,True)
   for it in range(7):
    nom=single(old).nominate(0,0,False) if it==6 else None;qq=fullq(0,nom) if it==6 else SOURCE[it];out('history_issue',[it+2,qq,nom],True);z,c,raw=issue(past,it+2,qq,q['g'],L,base);out('history_receipt',[z,c,raw]);old=old.updated(qq,z);paid+=c
   inc=nom if single(old).gain(0,nom)>0 else 0;assert paid<=294;out('prior_locked',[inc,paid,old.m[COMMON].tolist(),fresh.m[COMMON].tolist(),[float((old.m[fq]@VAL)) for fq in range(4,10)],[float((fresh.m[fq]@VAL)) for fq in range(4,10)]],True)
   for index in (0,1):
    j=tw[side if index==0 else 1-side];out('return',index)
    for t in (12,18):
     cache={};out('common_issue',[t,COMMON],True);z,cp,raw=prices(L,base,j,t,COMMON,q['g'],cache);out('common_receipt',[z,cp,raw],True)
     receipt={};states={};ix={};ticks={}
     for m in METHODS:
      s0=mode(old,fresh,rho,m);h=s0.read(COMMON,z);states[m]=h;receipt[m]=s0.observation(COMMON,z)
      if m=='fixed_same':ix[m]=ix['active'];continue
      qs=allowed(m)
      if m in ('ordinary','whole_again'):
       res=ticks['active'];ix[m]=min(qs,key=lambda o:(-res[o]['value'],res[o]['cost'],o))
      else:ix[m],res=h.choose(inc,cp,qs)
      ticks[m]=res
     ph=states['active'];a=ix['active'];out('choose',dict(q=ix,first=receipt['active'],rho=ph.rho,values={str(j):[r['value'],r['cost']] for j,r in ticks['active'].items()},forecast=None if a<0 else dict(old=ph.e[0].m[a].tolist(),fresh=ph.e[1].m[a].tolist(),mix=ph.forecast(a).tolist(),by_reading=ticks['active'][a]['nom'])),True)
     for m in METHODS:
      h=states[m];a=ix[m];out('test_issue',[m,a],True)
      if a<0:ob=None;ce=0;out('test_receipt',[None,0,None,None],True)
      else:
       ob,ce,raw=prices(L,base,j,t+1,a,q['g'],cache);pr=h.observation(a,ob);out('test_receipt',[ob,ce,raw,pr],True);h=h.read(a,ob)
      v=h.nominate(inc,cp+ce);qq=fullq(inc,v);pre=h.gain(inc,v);out('nominate',[v,qq,pre,h.rho],True);y,pf,raw=prices(L,base,j,t+2,qq,q['g'],cache);prediction=h.observation(qq,y);out('confirm',[y,pf,raw,prediction]);g=h.read(qq,y);post=g.gain(inc,v);act=v if post>0 else inc;C=cp+ce+pf;assert C<=128;out('final',dict(v=v,a=act,q=a,rawz=ob,y=y,cf=pf,cp=cp,extra=ce,total=C,original_rho=rho,after_common=states[m].rho,before_final=h.rho,after_final=g.rho,before_gain=pre,after_gain=post,if_hide_final=v if pre>0 else inc),True)
    out('done_return',index)
   # All decisions for both physical continuations are locked before any future performance is read. Common random numbers across the two return laws.
   for index in (0,1):
    j=tw[side if index==0 else 1-side]
    for t in range(40,88):
     f_,c=j.obs(t,range(4));out('held',[index,j.raw(t)])
   out('end',rt,True)
 z=dict(i=i,n=ct['enrolled'],ct=ct,sha=dig(f));wr(o/f'exit_{i}.json',z);return z
def main():
 o=W/'field';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),sandbox='local native heat simulators',protocol=dig(W/'PROTOCOL.md'),solver=dig(W/'learner441.py'),world=dig(W/'world441.py'),controller=dig(Path(__file__)),lock=dig(W/'fit'/'lock.json'),numerical=rd(W/'math_check.json'),methods=METHODS))
 with ProcessPoolExecutor(8) as pp:s=list(pp.map(field,range(8)))
 wr(o/'done.json',dict(utc=time.time(),shards=s,cases=sum(r['n'] for r in s)));print(enc([r['n'] for r in s]),flush=True)
if __name__=='__main__':main()

