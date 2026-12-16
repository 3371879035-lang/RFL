from common440 import *
from data439 import e
from field439 import masksraw,examine,frozen,bare
from value440 import shared,options
from decision440 import Decisions,choice
ARMS=('paired','direct','v439','whole_again','exchanged','hidden','fixed','trained','calibrated','cal_exchanged')
def panels(i,o,ct):
 c=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=ISSUE_SEED;c['starts'].update({'blind':BLIND})
 S,lib,ip,early,late=e.old.ev.sameC((c,o/'world'),i,None);agents={k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:e.old.ev.oldmodel(i,k) for k in 'UT'}
 for w in range(6):
  panel=S.panel('blind',w,84)[0]
  for k in 'UT':
   z=panel[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];E=e.Quiet(S,c,k,z,ref,'blind',w,early[k],late[k],e.Null());rng=np.random.default_rng(ISSUE_SEED+i*96293+w*491+int(k=='T')*1223+2473);batch=[]
   for h in rng.permutation(np.flatnonzero(z['reach']))[:24]:
    h=int(h);rr,p=e.old.ordinary(E,agents[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(rr['failed'])
    if p is None:continue
    bo,ep=p;a,*opts=[tuple(map(int,u)) for u in rr['opts']];b=next((v for v in opts if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted([a,b]);j=e.Case(E,rr,ep,rules);ties=[];codes=[]
    for t in (0,1):
     rf,cr=j.obs(t,(0,3));ties.append([cr[0]['bit'],cr[3]['bit'],rf['bit']]);codes.append(int(U[j.confirm(t,3)]))
    ct['two_legal']+=1;ct['double_tie']+=int(codes==[0,0])
    if codes==[0,0]:
     ct['enrolled']+=1;batch.append((dict(i=i,k=k,w=w,h=h,root=rr['rt'],g=rr['g'],r=rules,ties=ties,x=e.packx(bo,rules,rr['g'],ties).tolist(),original=e.reduced(bo)),j))
    E.cache.clear();E.re.clear();E.ro.clear()
   yield [i,k,w],batch
   ct.update({'native_'+n:v for n,v in E.ct.items()})
def permutation(roots):
 n=len(roots)
 if n<2:return list(range(n))
 # A circular permutation, with counts exactly preserved. Do not pair an identical root if avoidable.
 r=np.asarray(roots);d=min(range(1,n),key=lambda k:(int((r==np.roll(r,-k)).sum()),abs(k-n/2),k));return [(i+d)%n for i in range(n)]
def execute(i):
 lib=Library();head=Decisions();bank,kappa=frozen();o=W/'field';f=o/f'run_{i}.jsonl.gz';ct=Counter()
 with gzip.open(f,'xt',encoding='utf8',compresslevel=1) as ff:
  def note(t,x,flush=False):
   ff.write(enc([t,x])+'\n')
   if flush:ff.flush()
  for key,batch in panels(i,o,ct):
   note('panel',[key,len(batch)]);sequence=[]
   for q,j in batch:
    v0=bare(bank.scene(q['x'],kappa));prep=lib.prep(q['x']);note('case',[q,[j.raw(0),j.raw(1)],v0],True);reps=[]
    for t in (10,16):
     note('ordinary_issue',[t,v0],True);y0=int(j.confirm(t,v0));p0=j.cost(t,(0,v0));raw=masksraw(j,t,(0,v0));note('ordinary_receipt',[raw,y0,p0],True);vis=visible(q['r'],raw,v0,y0);post=Plan(lib.mixture(prep,vis),p0,v0,y0);pred,st,cv=head.read(shared(lib,prep,vis,p0),options(post));iq=choice(pred);sq=choice(st);cq=int(np.argmax(np.r_[0.,cv]));old=post.best(range(NQ));whole=post.best(range(WHOLE,NQ))
     note('forecast',dict(iq=iq,old=old,whole=whole,sq=sq,cq=cq,pred=pred.tolist(),st=st.tolist(),cv=cv.tolist(),prior_score=post.score.tolist(),question=post.ticket(iq)),True);reps.append((post,iq,old,whole,sq,cq))
    sequence.append(reps)
   perm=permutation([q['root'] for q,j in batch]);note('exchange_locked',perm,True)
   for pos,(q,j) in enumerate(batch):
    note('run',pos);oth=perm[pos]
    for r,t in enumerate((10,16)):
     post,iq,old,whole,sq,cq=sequence[pos][r];qs=dict(paired=iq,direct=0,v439=old,whole_again=whole,exchanged=sequence[oth][r][1],hidden=iq,fixed=head.primary.fixed,trained=sq,calibrated=cq,cal_exchanged=sequence[oth][r][5]);note('questions_locked',qs,True);cache={}
     for nm in ARMS:
      ix=qs[nm];note('issue',[nm,ix],True)
      if ix not in cache:cache[ix]=examine(j,q,t+1,ix)
      ob,px,rc=cache[ix];note('optional',[rc,ob,px],True)
      fq,oo=(0,0) if nm=='hidden' else (ix,ob);v=post.nomination(fq,oo);noread=v if post.net[fq,oo,v-1].sum()>0 else 0;note('nominate',[v,noread],True);y=j.confirm(t+2,v);pc=j.cost(t+2,(0,v));note('confirmation',[masksraw(j,t+2,(0,v)),y,pc]);act=post.act(fq,oo,v,y);C=post.paid+px+pc;assert C<=128
      note('retain',dict(q=ix,z=ob,v=v,u=y,a=act,noread=noread,c0=post.paid,cq=px,cf=pc,C=C),True)
    for t in range(40,88):
     ed,cs=j.factorial(t);note('held',[j.raw(t),ed,cs])
    note('end',q['root'])
    j.cache.clear();j.refs.clear()
   note('panel_end',key,True)
 out=dict(i=i,n=ct['enrolled'],counts=ct,sha=dig(f));wr(o/f'exit_{i}.json',out);return out
def main():
 o=W/'field';o.mkdir();(o/'world').mkdir();lock=rd(W/'fit'/'lock.json');wr(o/'start.json',dict(utc=time.time(),seed=ISSUE_SEED,start=BLIND,check=rd(W/'math_check.json'),locked=dig(W/'fit'/'lock.json'),calibration=dig(W/'fit'/'calibration.json'),sources={n:dig(W/n) for n in ('PROTOCOL.md','MODEL.md','CALIBRATION.md','common440.py','field440.py','value440.py','predict440.py','decision440.py','fit440.py')},baseline={n:dig(OLD/n) for n in ('field439.py','policy439.py','memory439.py')},arms=ARMS,global_fixed=lock['global_query']))
 with ProcessPoolExecutor(8) as pool:s=list(pool.map(execute,range(8)))
 z=dict(utc=time.time(),sources=s,cases=sum(a['n'] for a in s));wr(o/'done.json',z);print(enc([z['cases'],[a['n'] for a in s]]),flush=True)
if __name__=='__main__':main()

