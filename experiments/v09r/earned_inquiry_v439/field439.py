from data439 import *
from memory439 import visible,LOCAL,QQ,LAG,ar
from policy439 import Library,Plan,WHOLE,NQ,describe
NAMES=('adaptive','direct','old_ordinary','more_ordinary','only_ordinary','pre_receipt','extra_hidden','forced_local')
def masksraw(j,t,ms):
 z=j.raw(t);return dict(t=t,ref=z['ref'],ctrl={v:z['ctrl'][v] for v in ms})
def issues(post,masked):
 direct=0;wh=range(WHOLE,NQ);loc=range(1,WHOLE);ad=post.best(range(NQ))
 return dict(adaptive=ad,direct=0,old_ordinary=0,more_ordinary=post.best(wh),only_ordinary=post.best([0,*wh]),pre_receipt=masked.best(range(NQ)),extra_hidden=ad,forced_local=post.best(loc))
def examine(j,q,t,iq):
 if not iq:return 0,0,dict(kind='none')
 if iq>=WHOLE:
  v=iq-WHOLE+1;z=j.confirm(t,v);p=j.cost(t,(0,v));return z,p,dict(kind='whole',raw=masksraw(j,t,(0,v)))
 d=(iq-1)//3;dt=LAG[(iq-1)%3];tm=q['r'][d//2][0];l,h,m,base=pair(j,t,d);l.go(tm+dt);h.go(tm+dt);ll=l.public.get(tm+dt);rr=h.public.get(tm+dt)
 g=0 if ll is None and rr is None else 1 if rr is None else 2 if ll is None else 3 if ll[1:9]==rr[1:9] else 4;o=m//5*5+g
 return o,len(l.s.sub)+len(h.s.sub),dict(kind='local',t=t,d=d,lag=dt,l=l.proof(),h=h.proof())
def episode(q,j,bank,k,lib,note):
 s=bank.scene(q['x'],k);v0=bare(s);prep=lib.prep(q['x']);pm=lib.mixture(prep,None);note('case',[q,[j.raw(0),j.raw(1)],v0],True)
 for t in [10,16]:
  note('common_issued',[t,v0],True);y0=j.confirm(t,v0);p0=j.cost(t,(0,v0));raw=masksraw(j,t,(0,v0));note('common_receipt',[raw,y0,p0],True)
  masked=Plan(pm,p0,v0,None);r=visible(q['r'],raw,v0,y0);post=Plan(lib.mixture(prep,r),p0,v0,y0);wh=issues(post,masked);s0,n0=s.update(s.prior,s.nn,v0,y0);oldnom=s.nominate(s0,n0)[0]
  ts={str(ix):post.ticket(ix) for ix in set(wh.values())};note('issues',dict(q=wh,scores=post.score.tolist(),masked_scores=masked.score.tolist(),pre_ticket=masked.ticket(wh['pre_receipt']),tickets=ts),True)
  bought={}
  for name in NAMES:
   ix=wh[name];note('buy',[name,ix],True)
   if ix not in bought:bought[ix]=examine(j,q,t+1,ix)
   o,pe,rc=bought[ix];note('observation',[rc,o,pe],True);jq=0 if name=='extra_hidden' else ix;oq=0 if name=='extra_hidden' else o
   if name=='old_ordinary':v=oldnom;fore=s.forecast(s0,n0)@EYE
   else:v=post.nomination(jq,oq);fore=post.post_fore(jq,oq)
   note('nominate',[v,fore.tolist()],True);y=j.confirm(t+2,v);pc=j.cost(t+2,(0,v));note('confirm',[masksraw(j,t+2,(0,v)),y,pc])
   if name=='old_ordinary':ww,nn=s.update(s0,n0,v,y);a=s.leave(ww,nn,v)
   else:a=post.act(jq,oq,v,y)
   assert p0+pe+pc<=128;note('keep',dict(name=name,iq=ix,o=o,nom=v,act=a,y=y,common=p0,extra=pe,confirm=pc,total=p0+pe+pc),True)
 for t in range(40,88):
  z,c=j.factorial(t);note('held',[j.raw(t),z,c])
 note('end',q['root'])
def worker(i):
 bank,k=frozen();lib=Library();o=H/'field';f=o/f'run_{i}.jsonl.gz';ct=Counter()
 with gzip.open(f,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(a,z,flush=False):
   fp.write(enc([a,z])+'\n')
   if flush:fp.flush()
  for q,j in cases(i,'blind',o,ct):episode(q,j,bank,k,lib,note)
 res=dict(i=i,n=ct['enrolled'],counts=ct,sha=dig(f));wr(o/f'exit_{i}.json',res);return res
if __name__=='__main__':
 o=H/'field';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),seed=SEED,start=START,window=WINDOW,lock=dig(H/'fit'/'lock.json'),input={n:dig(H/n) for n in ['PROTOCOL.md','SHADOW.md','fit439.py','policy439.py','field439.py','memory439.py','data439.py']},arms=NAMES,numeric=rd(H/'value_check.json')))
 with ProcessPoolExecutor(8) as pp:res=list(pp.map(worker,range(8)))
 wr(o/'done.json',dict(utc=time.time(),workers=res));print([r['n'] for r in res],flush=True)

