from native402 import *
from actor402 import Agent
from hypothesis402 import hypotheses
from concurrent.futures import ProcessPoolExecutor
import time,hashlib
POLS=('explanation','covariance','practical','uniform_draw','confirm_only')
def replay_action(stream,r):
 tr=r['tr'];su=r['sub'];di=[v[2] for v in tr];assert su[4]==stream.early
 for t in range(5,len(tr)):assert stream.next(t,tr[t][0]+[tr[t][1]],su[:t],di[:t],tr[4][0])==su[t]
def src(args):
 i,c,r,main,sp,wire=args;W,lib,ip,early,late=sameC((c,r),i,None)
 with (main/str(i)/'last.pkl').open('rb') as f:sn=pickle.load(f)
 agents={k:Agent(early[k],late[k],sn[k],np.load(P/'tuition1'/f'{i}{k}.npy')) for k in 'UT'};tot=Counter();upall=Counter()
 for w in range(1 if wire else sp['panels']):
  Z,_,d,up,uc=W.panel('blind',w,sp['pool']);rr=np.random.default_rng(sp['seed']+i*10007+w*89141);ct=Counter();uu=Counter(up);uu.update(uc);upall.update(uu)
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,b,'blind',w,early[k],late[k],f);rows=[]
    for h0 in rr.permutation(np.flatnonzero(z['reach']))[:(7 if wire else sp['tasks'])]:
     h=int(h0);E.stage='initial';a=E.start(h);cp=agents[k].begin(z['x'][h],a['b'],a['g'],a['legal']);m=cp.menu;E.log('start_whole',h,codes(m));z0=E.play(h,-1,m[0]);replay_action(cp.enact(),z0);ins=cp.after(z0);E.log('observation',h,z0['sid'],z0['bit'],a['g'],ins is not None);basic=dict(h=h,rt=a['rt'],g=a['g'],normal=z0['sid'],bit=z0['bit'],menu=codes(m))
     if ins is None:rows.append(basic);continue
     B=ins.B;H,on=hypotheses(B.c);rnd=int(rr.integers(len(B.a)));p={n:ins.select(n,rnd) for n in POLS};qs={n:v.q for n,v in p.items()};E.stage='issue_first';E.log('q',h,qs,B.pairs,B.m,B.C,B.R,ins.Z['features']@agents[k].expl);E.stage='answer_first';first,ref0=E.slate(h,0,m,dict.fromkeys(v for q in p.values() for v in q.pair));nom={}
     for n,s in p.items():
      aa,bb=s.pair;nom[n]=s.nominate(first[aa][0]-first[bb][0]);E.log('nom',h,n,ref0,first[aa][1],first[bb][1],s.p)
     E.stage='confirm_whole';confirm,ref1=E.slate(h,1,m,[0,*dict.fromkeys(nom.values())]);keep={}
     for n,s in p.items():
      keep[n]=s.keep(confirm[s.p][0]-confirm[0][0]);E.log('confirm',h,n,ref1,confirm[s.p][1],confirm[0][1],keep[n])
     E.stage='sealed';E.log('lock',h,keep);E.stage='future_evaluation';future=[E.paths(h,t,m) for t in range(2,2+(4 if wire else sp['held']))]
     # Independently replay each full submitted action stream of the portable controller against fresh native observations.
     for slot,spec in enumerate(m):replay_action(cp.enact(slot),E.play(h,2,spec))
     E.stage='offline_matched_table';orig=[E.paths(h,t,m) for t in (0,1)];Y,ids=zip(*(orig+future));rows.append(dict(**basic,alias=B.c,pairs=B.pairs,qs=qs,m=B.m,C=B.C,R=B.R,weights_score=ins.Z['features']@agents[k].expl,practical=agents[k].ask.predict(B),covariance=ins.Z['inf'],nom=nom,kept=keep,post1={n:H@s.m for n,s in p.items()},post2={n:H@s.after for n,s in p.items()},table=Y,receipts=ids,mask=on))
    put(d/(k+'_trials.json'),rows);ct.update(E.ct)
  put(d/'extras.json',dict(main=ct,up=uu));tot.update(ct)
 return dict(main=tot,up=upall)
def main():
 r=P/sys.argv[1];main=P/sys.argv[2];wire='--wire' in sys.argv;r.mkdir();sp=j(P/'hypothesis_contract.json');c=j(main/'start.json')['cfg'];assert (main/'last.pkl').exists() or all((main/str(i)/'last.pkl').exists() for i in c['sources']);c['starts']['blind']=sp['starts']+(200000000 if wire else 0);t=time.monotonic();files=('hypothesis_contract.json','tuition402.py','hypothesis402.py','actor402.py','native_hypothesis402.py');put(r/'start.json',dict(cfg=c,sp=sp,hashes={s:hashlib.sha256((P/s).read_bytes()).hexdigest() for s in files},tuition=j(P/'tuition1/fit.json'),wave=j(main/'practice_end.json')['waves']));out=[]
 with ProcessPoolExecutor(min(4,len(c['sources']))) as ex:out=list(ex.map(src,[(i,c,r,main,sp,wire) for i in c['sources']]))
 put(r/'exit.json',dict(complete=True,cost=out,wall=time.monotonic()-t));print(out,flush=True)
if __name__=='__main__':main()

