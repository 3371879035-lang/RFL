"""Four entire policies from the same untouched root, measuring an otherwise missing interaction."""
from plant401 import V,Session,pub,P,OLD,j,put,prep,feat,utility,Trained
import io,gzip,json,numpy as np,pickle,hashlib,time,sys,multiprocessing as mp,traceback
from collections import Counter
def one(arg):
 i,r,C,F=arg;W=V.World(i,C,r);root=P/'run1'/str(i);laws=j(V.LAST/'app1'/str(i)/'library.json');ip={k:V.init394(i,k)['augmented'] for k in 'UT'};early={k:Trained.load(OLD/'run2/portable'/str(i)/k,'live').model for k in 'UT'};pol={}
 for k in 'UT':
  with (root/(k+'_last.pkl')).open('rb') as f:pol[k]=pickle.load(f)['inc']
 costs=Counter()
 for w in range(F['panels']):
  Z,_,d,up,co=W.panel('blind',w,84);summary={};meter=Counter()
  with gzip.open(d/'raw.jsonl.gz','xt',encoding='utf8',compresslevel=2) as fh:
   def log(*y):fh.write(json.dumps(y,separators=(',',':'),default=lambda t:t.tolist())+'\n')
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,laws[k],ip[k]);rr=np.random.default_rng(F['seed']+i*439+w*27011+(k=='T'));hs=rr.permutation(np.flatnonzero(z['reach']))[:F['roots_per_panel_track']];assert len(hs)==F['roots_per_panel_track'];result=[];summary[k]=result
    for h in hs:
     h=int(h);rt=int(z['ids'][h]);g=int(z['g'][h]);e0=int(b[h]);x=prep(z['x'][h],e0,g,z['legal'][h]);e1=int(early[k].early(x,e0,z['legal'][h],True));log('locked',k,h,rt,g,e0,e1,pol[k].name);buf=io.StringIO();yy=V.Native(W,buf).run(k,z,h,'reference','factor')[0];yr=json.loads(buf.getvalue().splitlines()[-1]);assert yr[0]=='finished' and yy['bit']==yr[7];log('reference',k,h,rt,yr);end0=yy['bit'];meter.update(episodes=1,steps=len(yr[8]));Y={};dec={}
     for i0,e in enumerate((e0,e1)):
      for i1 in range(2):
       s=Session(W,z,h,e);closed=not i1;depth=0;act=None;read=[]
       while s.e.live:
        t=len(s.sub);o=list(s.ob());req=o[9]
        if not closed:
         X=feat(x,e,t,o,s.sub,s.did,s.o4[:9],early[k]);p=int(pol[k].step(X,depth));read.append([t,p])
         if p==5:depth+=1
         else:
          closed=True
          if p<4:assert p!=o[9];req=p;act=[t,p]
        s.send(t,req,o)
       y=s.e.finish();tr=pub(y);sid=str(i0)+str(i1);Y[sid]=utility(end0,int(y.result),g);dec[sid]=act;log('end',k,h,rt,sid,e,int(y.result),tr,s.sub,act,read);meter.update(episodes=1,steps=len(tr))
     result.append(dict(h=h,rt=rt,g=g,e=[e0,e1],Y=Y,late=dec))
  put(d/'factor.json',summary);put(d/'cost.json',dict(native=meter,upstream=up,upstream_cost=co));costs.update(meter)
 return i,costs
def work(arg):
 try:return one(arg)
 except BaseException:(arg[1]/('error_'+str(arg[0])+'.txt')).write_text(traceback.format_exc(),encoding='utf8');raise
def main():
 r=P/'factor_run1';r.mkdir();F=j(P/'factor_contract.json');C=j(P/'run1/start.json')['cfg'];C['starts']['blind']=F['start'];put(r/'start.json',dict(contract=F,checksum=hashlib.sha256((P/'factor401.py').read_bytes()).hexdigest()));cc=Counter();t=time.monotonic();ok=False
 try:
  with mp.get_context('spawn').Pool(3) as pool:
   for i,c in pool.imap_unordered(work,[(i,r,C,F) for i in F['sources']]):cc.update(c);print(i,c,flush=True)
  assert cc['episodes']==3840;ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-t,cost=cc))
if __name__=='__main__':main()
