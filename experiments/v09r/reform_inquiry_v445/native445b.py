from field445b import *
from fit444 import Policy

class QuestionRun:
 def __init__(self,co,q,s,normal,cz,policy):
  self.q=q;self.s=s;self.co=co;self.u=s.table(1,.5);self.d=s.table(2,.5);xo=summarize(co,q,co.table(q,.5),normal,cz);self.X,self.Z,self.an=features(s,co,self.u,self.d,xo,normal);self.pol=policy
 def cert(self):
  return dict(q=self.q.code(),L=[self.s.th,self.s.cut],ab=list(self.co.ab),left=self.s.sh,joint=self.s.jh,vt=np.r_[self.u['v'],self.d['v']],pre=np.r_[self.u['pre'],self.d['pre']],keep=[self.u['keep'].astype(int),self.d['keep'].astype(int)],bill=[self.s.lp,self.s.full])

class Desk:
 def __init__(self,board,src,L,base,note,ct):
  self.board=board;self.src=src;self.L=L;self.base=base;self.note=note;self.ct=ct;self.wholes={};self.parts={}
 def get(self,t,q):
  k=(int(t),int(q))
  if k not in self.wholes:
   z,c,pr=issue(self.board,t,q,self.src['g'],self.L,self.base);self.note('trial',[t,q,z,c,pr]);self.wholes[k]=z,c;self.ct['whole_runs']+=1;self.ct['whole_steps']+=c
  return self.wholes[k]
 def part(self,t,qr,right):
  q=qr.q.qi;a,b,tm,en=descriptor(q,self.src['r']);k=(t,a,b,tm,en)
  if k not in self.parts:
   l,d,c=issueleft(self.board,t,q,self.src['r']);self.parts[k]=[l,d,c,None,None];self.note('Lsample',[t,q,d,c,l.proof()]);self.ct['left_runs']+=1;self.ct['left_steps']+=c
  o=self.parts[k]
  if not right:return qr.s.bit(o[1]),o[2]
  if o[3] is None:
   r,d,c=issueright(o[0],self.board,t,q,self.src['r']);o[3:]=[d,c];self.note('Rsample',[t,q,d,c,r.proof()]);self.ct['right_runs']+=1;self.ct['right_steps']+=c
  return qr.q.sign(o[3]),o[4]
 def result(self,name,t,I,cp,plan,lev,sz):
  self.note('nominate',[name,t,I,int(plan['v']),int(plan['mask']),int(plan['extra']),lev,sz]);z,c=self.get(t+2,fullq(I,plan['v']));o=finish(plan,z,c,I,cp);self.note('keep',[name,z,c,o]);return o,z
 def ordinary(self,name,t,h,I,cp,oq):
  p=sign_normal(h,oq,I,cp,t,self.get);o,z=self.result(name,t,I,cp,p,0,[-1,-1]);return o,p['h'].read(fullq(I,p['v']),z)
 def investigate(self,name,t,h,I,cp,oq,qr,how):
  co=qr.co;gate=qr.pol.first('full0',qr.X,qr.an);go=co.valid and (how!='buy' or gate>0)
  self.note('open',[name,t,bool(go),float(gate),how])
  if not go:
   out,h2=self.ordinary(name,t,h,I,cp,oq);return out,h2,0,[-1,-1]
  s,lc=self.part(t+1,qr,False);bid=qr.pol.second('full0',np.r_[qr.Z[s],lc/B],qr.an[3+s]);more=(how!='buy' or bid>0)
  self.note('scout',[name,s,lc,bool(more),float(bid)]);z=-1
  if more:
   z,rc=self.part(t+1,qr,True);fee=lc+rc;idx=2*s+z;level=2
  else:fee=lc;idx=s;level=1
  tab=qr.s.table(level,0.) if how=='mask' else (qr.d if more else qr.u)
  p=private_plan(tab,idx,fee);out,last=self.result(name,t,I,cp,p,level,[s,z]);return out,h.read(fullq(I,p['v']),last),level,[s,z]

def oldq(co,rules,atlas,ids,normal,cz,pol):
 q=co.best(rules);return QuestionRun(co,q,Signed(co,q,atlas,ids),normal,cz,pol)
def initial(src,boards,L,atlas,cfg,note,ct):
 x=np.asarray(src['x']);ot=L.task(x);at,cc,ids=atlas.lookup(x);base=ot[3];prior=Expert(at,cfg['k']);learn=prior;old=Expert(ot,cfg['k']);side=source_law(src['root']);bill=0
 for j in range(7):
  v=single(old).nominate(0,0,False) if j==6 else None;q=SOURCE[j] if j<6 else fullq(0,v);z,c,pf=issue(boards[side],2+j,q,src['g'],L,base);note('source',[2+j,q,z,c,pf]);old=old.updated(q,z);learn=learn.updated(q,z);bill+=c
 I=v if single(old).gain(0,v)>0 else 0;ct['source_steps']+=bill;note('carry',[I,bill]);return base,cc,ids,side,mode(learn,prior,cfg['rho'],'active'),I,bill
def shared(d,src,atlas,cc,ids,h,I,pol):
 note=d.note;cz,cp=d.get(12,COMMON);h1=h.read(COMMON,cz);co=Composer(h1,I,cp,cc);oq,_,nv=Splan(h1,I,cp);qr=oldq(co,src['r'],atlas,ids,nv,cz,pol);note('first_signed',qr.cert())
 f,hf,lev,sz=d.investigate('old_first',12,h1,I,cp,oq,qr,'forced');o,ho=d.ordinary('plain_first',12,h1,I,cp,oq)
 state=0 if not lev else (2 if f[0]!=I else 1);fsm=[state,lev,*sz,int(f[2]),int(f[0]),I];note('first_memory',fsm)
 cz,cp=d.get(22,COMMON);hf=hf.read(COMMON,cz);ho=ho.read(COMMON,cz);co=Composer(hf,f[0],cp,cc);oq,_,normal=Splan(hf,f[0],cp)
 return f,o,hf,ho,fsm,co,oq,normal,cz,cp

def observe_future(board,src,n,start,b,note,ct,pack=False):
 roads=[];yy=[]
 for t in range(start,start+n):
  rf,cs=board.obs(t,range(4));rr=board.raw(t);yy.append([effect(cs[v]['bit'],rf['bit'],src['g']) for v in range(4)]);ct['future_steps']+=rf['steps']+sum(len(c['sub']) for c in cs.values());note('future',[b,t,rr])
  if pack and (t-start)%2==0:roads.append(rr)
 if not pack:return np.asarray(yy,'i1')
 n=len(roads);ob=np.zeros((n,4,15,8),'i2');ac=np.full((n,4,15),-1,'i2');ll=np.zeros((n,4),'i2')
 for i,row in enumerate(roads):
  for k in range(4):
   tr=row['ctrl'][k]['tr'];l=len(tr);ll[i,k]=l;ac[i,k,:l]=[r[2] for r in tr];ob[i,k,:l]=[r[0][1:9] for r in tr]
 ds=[];ss=[]
 for q in range(len(QUERY)):
  a,b,t,p=descriptor(q,src['r']);la=ll[:,a]>p;lb=ll[:,b]>p;ex=ll[:,a]>t;v=ac[:,a,t];ss.append(np.c_[la,ex,*[ex&(v==j) for j in range(4)],(ob[:,a,p]-ob[:,a,t])*la[:,None]])
  ds.append(np.c_[la,lb,ex&(ll[:,b]>t)&(v!=ac[:,b,t]),(ob[:,b,p]-ob[:,a,p])*(la&lb)[:,None]])
 return np.asarray(yy,'i1'),np.stack(ss,1).astype('i2'),np.stack(ds,1).astype('i2')
def run_one(job):
 ph,i=job;train=ph=='practice';o=W/('practice_b' if ph=='practice' else ph);cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');L=Library();atlas=BothAtlas(L);pol=Policy();ct=Counter();rows=[]
 if not train:
  from policy445 import Models,field
  models=Models()
 raw=o/f'raw_{i}.jsonl.gz'
 with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as ff:
  def note(k,v):ff.write(enc([k,v])+'\n')
  for src,boards in newcases(i,ph,o,ct):
   rt=src['root'];note('case',src);base,cc,ids,side,h,I,bill=initial(src,boards,L,atlas,cfg,note,ct);branch=[]
   for b in (0,1):
    note('branch',b);board=boards[side^b];d=Desk(board,src,L,base,note,ct);f,o1,hf,ho,fsm,co,oq,normal,cz,cp=shared(d,src,atlas,cc,ids,h,I,pol)
    z=dict(mem=fsm,first=f,firstO=o1,prior=co.adv,valid=co.valid,cp=cp)
    if train:
     ordinary,_=d.ordinary('shared_plain',22,hf,f[0],cp,oq);z['O']=ordinary
    else:z.update(field(models,d,src,atlas,ids,hf,ho,f,o1,fsm,co,oq,normal,cz,cp,pol))
    branch.append(z)
   for b in (0,1):
    res=observe_future(boards[side^b],src,32 if train else 48,100 if train else 200,b,note,ct,train)
    if train:branch[b]['y'],branch[b]['L'],branch[b]['D']=res
    else:branch[b]['y']=res
   row=dict(rt=rt,inc=I,ch=bill,rules=src['r']);row.update({k:np.asarray([v[k] for v in branch]) for k in branch[0]});rows.append(row);note('end',rt)
   if len(rows)%100==0:ff.flush();print(ph,i,len(rows),flush=True)
 dp=o/f'data_{i}.npz';assert not dp.exists();np.savez_compressed(dp,**{k:np.asarray([r[k] for r in rows]) for k in rows[0]})
 meta=dict(i=i,n=len(rows),counts=ct,raw=dig(raw),data=dig(dp));wr(o/f'exit_{i}.json',meta);return meta
def main(ph):
 assert ph in ('practice','blind');o=W/('practice_b' if ph=='practice' else ph);o.mkdir();(o/'world').mkdir();fs=['PROTOCOL.md','native445b.py','field445b.py','CAPTURE_NOTE.md','MODEL.md']+(['fit445.py','policy445.py','fit/lock.json'] if ph=='blind' else [])
 wr(o/'start.json',dict(utc=time.time(),seed=SEED445,windows=WINDOW445[ph],files={k:dig(W/k) for k in fs},frozen_old={k:dig(PRE/k) for k in ('fit/lock.json','inquiry444.py','bank/done.json')}))
 with ProcessPoolExecutor(8) as pool:ss=list(pool.map(run_one,[(ph,i) for i in range(8)]))
 wr(o/'done.json',dict(utc=time.time(),n=sum(s['n'] for s in ss),shards=ss));print(enc([s['n'] for s in ss]),flush=True)
if __name__=='__main__':main(sys.argv[1])

