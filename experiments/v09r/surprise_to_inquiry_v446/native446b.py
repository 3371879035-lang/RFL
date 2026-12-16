from world446 import *
from questions446 import *
from gates446b import routes
import world446 as fresh
from policy445 import Models as PriorGenerator,build as build445
ARMS=('innovation','shared','coarse','wrong_link','plain_after_same','ordinary_twice','quarter','previous_pool','paid_pool','paid_innovation','paid_coarse','paid_wrong','same_paid_mask')
def main_shard(job):
 ph,i=job;tr=ph=='practice';o=BASE/('practice_valid' if ph=='practice' else ph);L=Library();atlas=BothAtlas(L);pol=Policy();cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');gen=Bank();ct=Counter();rows=[]
 if not tr:buyer=rd(BASE/'buyer'/'lock.json')['models'];og=PriorGenerator()
 raw=o/f'raw_{i}.jsonl.gz'
 with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as ff:
  def note(k,v):ff.write(enc([k,v])+'\n')
  for src,boards in fresh.newcases(i,ph,o,ct):
   rt=src['root'];note('case',src);base,cc,ids,side,h,I,bill=initial(src,boards,L,atlas,cfg,note,ct);br=[]
   for b in (0,1):
    note('branch',b);board=boards[side^b];d=Desk(board,src,L,base,note,ct);f,o1,hf,ho,E,co,oq,normal,cz,cp=open_pair(d,src,atlas,cc,ids,h,I,pol);r=src['r'];old=oldq(co,r,atlas,ids,normal,cz,pol);fallback=(old,-1,np.zeros(5));plans=[]
    for k in range(4):plans.append(gen.make(k,E,co,r,atlas,ids,normal,cz,pol,fallback if k==0 else plans[0]))
    Q=[z[0] for z in plans];origin=np.array([z[1] for z in plans]);X=np.stack([compact(q,info) for q,_,info in plans]);eq=np.array([same(q,Q[0]) for q in Q]);note('second_public',[cz,cp,f[0],oq,normal,co.valid,co.adv])
    for k,(q,j,inf) in enumerate(plans):note('propose',[k,j,inf,X[k],q.cert()])
    def route(name,idx,mask=False):
     if idx==0:
      out1,_=d.ordinary(name,22,hf,f[0],cp,oq);return out1,0,[-1,-1]
     return probe(d,name,22,hf,f[0],cp,oq,Q[idx-1],mask)
    z=dict(first=f,firstO=o1,E=E,X=X,origin=origin,same=eq,valid=co.valid,prior=co.adv,cp=cp,q=np.array([[qr.q.qi,*qr.co.ab] for qr in Q]),hyp=np.stack([qr.s.jh for qr in Q]),vt=np.stack([np.r_[qr.u['v'],qr.d['v']] for qr in Q]))
    if tr:
     v=[route('practice_'+str(j),j) for j in range(5)];z.update(route=[v0[0] for v0 in v],levels=[v0[1] for v0 in v],reads=[v0[2] for v0 in v])
    else:
     # All proposals and bids are settled before any second-visit private probe.
     plans0=[routes(buyer,X,E,eq,co.valid,k) for k in ('innovation','pool','status','mislinked')];qd=routes(buyer,X,E,eq,co.valid,'innovation','quarter')
     E0=E.copy();E0[:,2:]=0;qz=gen.make(1,E0,co,r,atlas,ids,normal,cz,pol,plans[0]);q0=qz[0];X0=X.copy();X0[1]=compact(q0,qz[2]);eq0=eq.copy();eq0[1]=same(q0,Q[0]);z0=routes(buyer,X0,E0,eq0,co.valid,'innovation')
     got=plans0[0][0];null=z0[0];mainphys=None if got==0 else descriptor(Q[got-1].q.qi,r);nullphys=None if null==0 else descriptor((Q[0] if null==1 else q0).q.qi,r)
     z['offset']=np.asarray([not same(q0,Q[1]),descriptor(q0.q.qi,r)!=descriptor(Q[1].q.qi,r),null!=got,mainphys!=nullphys]);note('mute_innovation',[q0.cert()['q'],z0,z['offset']]);note('bids',[plans0,qd])
     prev,_,_=build445(og,'pool',0,co,r,atlas,ids,normal,cz,pol,old);note('previous',prev.cert());note('masked',[signature(Q[1].s.table(lev,0.)) for lev in (1,2)])
     output=[];levels=[];answers=[];dec=[];choices=[*[v[0] for v in plans0],0,-1,qd[0],-2,1,2,3,4,2]
     for j,(name,idx) in enumerate(zip(ARMS,choices)):
      note('chosen',[name,int(idx)])
      if idx==-1:
       qo,_,_=Splan(ho,o1[0],cp);out1,_=d.ordinary(name,22,ho,o1[0],cp,qo);lev=0;sz=[-1,-1]
      elif idx==-2:
       out1,_,lev,sz=d.investigate(name,22,hf,f[0],cp,oq,prev,'buy')
      else:out1,lev,sz=route(name,idx,j==12)
      output.append(out1);levels.append(lev);answers.append(sz);dec.append(idx)
     # Purely an after-decision observer for applying the fixed continuous forecasting head to old public measurements.
     l0,d0=free(co,atlas,ids);z['freeL']=l0.astype('f4');z['freeD']=d0.astype('f4');z.update(route=output,levels=levels,reads=answers,choice=dec)
    br.append(z)
   for b in (0,1):br[b]['y']=observe_future(boards[side^b],src,32 if tr else 48,110 if tr else 220,b,note,ct)
   row=dict(rt=rt,inc=I,ch=bill,rules=r);row.update({k:np.asarray([v[k] for v in br]) for k in br[0]});rows.append(row);note('end',rt)
   if len(rows)%100==0:ff.flush();print(ph,i,len(rows),flush=True)
 dp=o/f'data_{i}.npz';assert not dp.exists();np.savez_compressed(dp,**{k:np.asarray([v[k] for v in rows]) for k in rows[0]});meta=dict(i=i,n=len(rows),ct=ct,data=dig(dp),raw=dig(raw));wr(o/f'exit_{i}.json',meta);return meta
def main(ph):
 assert ph in ('practice','blind');o=BASE/('practice_valid' if ph=='practice' else ph);o.mkdir();(o/'world').mkdir();files=['PROTOCOL.md','MODEL.md','basis446.py','world446.py','genfit446.py','questions446.py','native446b.py','gates446b.py','CAPTURE.md','generator/lock.json']+(['buyer/lock.json'] if ph=='blind' else []);wr(o/'start.json',dict(utc=time.time(),seed=SEED446,starts=START446,windows=WINDOW446[ph],source={k:dig(BASE/k) for k in files},previous=dig(V445/'fit'/'lock.json')))
 with ProcessPoolExecutor(8) as pool:ss=list(pool.map(main_shard,[(ph,i) for i in range(8)]))
 wr(o/'done.json',dict(n=sum(s['n'] for s in ss),utc=time.time(),shards=ss));print(enc([s['n'] for s in ss]),flush=True)
if __name__=='__main__':main(sys.argv[1])

