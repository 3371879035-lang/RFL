from native402 import *
from native_hypothesis402 import replay_action
from actor402 import Agent
from receipt_actor402_r2 import ReceiptTrial,MODES
from concurrent.futures import ProcessPoolExecutor
import time,hashlib
def src(t):
 i,c,r,main,sp,wire=t;W,lib,ip,early,late=sameC((c,r),i,None)
 with (main/str(i)/'last.pkl').open('rb') as f:sn=pickle.load(f)
 ag={k:Agent(early[k],late[k],sn[k]) for k in 'UT'};weights={}
 for k in 'UT':
  with np.load(P/('receipt_tuition_wire2' if wire else 'receipt_tuition1')/f'{i}{k}.npz') as z:weights[k]=[z[f'w{x}'] for x in range(3)]
 total=Counter();up=Counter()
 for w in range(1 if wire else sp['panels']):
  Z,_,d,u1,u2=W.panel('blind',w,sp['pool']);uu=Counter(u1);uu.update(u2);up.update(uu);ct=Counter()
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    out=[];z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,b,'blind',w,early[k],late[k],f);rng=np.random.default_rng(sp['seed']+i*17401+w*8521+int(k=='U'))
    for h in rng.permutation(np.flatnonzero(z['reach']))[:(7 if wire else sp['tasks'])]:
     h=int(h);a=E.start(h);ep=ag[k].begin(z['x'][h],a['b'],a['g'],a['legal']);m=ep.menu;E.stage='ordinary';E.log('start',h,codes(m));orig=E.play(h,-1,m[0]);replay_action(ep.enact(),orig);ins=ep.after(orig);basic=dict(h=h,rt=a['rt'],g=a['g'],original=orig['sid'],bit=orig['bit'],menu=codes(m));E.log('observed',h,orig['sid'],ins is not None)
     if ins is None:out.append(basic);continue
     rr=ReceiptTrial(ins,weights[k]);left,right=map(int,rr.pair);E.stage='first_pair';E.log('q',h,rr.q,left,right);z0,s0=E.slate(h,0,m,[left,right]);l=E.play(h,0,m[left]);r0=E.play(h,0,m[right]);dy=z0[left][0]-z0[right][0];nom=rr.read(dy,l,r0);E.log('nom',h,nom,s0,l['sid'],r0['sid'],dy,rr.fact);E.stage='confirm';z1,s1=E.slate(h,1,m,dict.fromkeys([0,*nom.values()]));delta={n:z1[p][0]-z1[0][0] for n,p in nom.items()};keep={n:rr.keep(n,v) for n,v in delta.items()};rs={n:[s1,z1[p][1],z1[0][1]] for n,p in nom.items()};E.log('keep',h,keep,rs,delta);E.stage='future';fut=[E.paths(h,t,m) for t in range(2,2+sp['held'])];Y,ids=zip(*fut)
     for n,p in keep.items():replay_action(ep.enact(p),E.play(h,2,m[p]))
     B=ins.B;out.append(dict(**basic,idx=B.c,prior=B.m,C=B.C,R=B.R,q=rr.q,pair=rr.pair,pred=rr.pred,nom=nom,kept=keep,first=[s0,l['sid'],r0['sid']],dy=dy,rs=rs,delta=delta,table=Y,ids=ids))
    put(d/(k+'_records.json'),out);ct.update(E.ct)
  put(d/'counts.json',dict(main=ct,up=uu));total.update(ct)
 return dict(main=total,up=up)
def main():
 r=P/sys.argv[1];main=P/sys.argv[2];wire='--wire' in sys.argv;r.mkdir();sp=j(P/'receipt_contract.json');c=j(main/'start.json')['cfg'];c['starts']['blind']=sp['wire_starts' if wire else 'starts'];t=time.monotonic()
 files=['receipt_contract.json','receipt402_r2.py','receipt_actor402_r2.py','receipt_tuition402_r2.py','native_receipt402_r2.py'];put(r/'start.json',dict(cfg=c,sp=sp,hashes={s:hashlib.sha256((P/s).read_bytes()).hexdigest() for s in files},tuition=j(P/('receipt_tuition_wire2' if wire else 'receipt_tuition1')/'fit.json')));S=c['sources']
 with ProcessPoolExecutor(min(3,len(S))) as ex:z=list(ex.map(src,[(i,c,r,main,sp,wire) for i in S]))
 put(r/'exit.json',dict(complete=True,cost=z,wall=time.monotonic()-t));print(z,flush=True)
if __name__=='__main__':main()

