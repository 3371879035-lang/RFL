from pathlib import Path
import sys,os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
P=Path(__file__).resolve().parent;V8=P.parent;sys.path.insert(0,str(V8))
from run408 import sameC,V,Board,S4,xrun,codes,put,j,np,facts,u,Learner,V5,programs,effect,model,sha,issue,Counter,ProcessPoolExecutor,time,gzip,json
from portable408 import Policy
from leave408 import Gate,phi,empirical
def train(i,k,root):
 A=None;rhs=None;ys=0.;weight=0.;n=Counter();hashes={}
 for dp in sorted(root.glob('*_trial')):
  path=dp/(k+'_cases.json');hashes[dp.name]=sha(path)
  X=[];Y=[]
  for r in j(path):
   if 'q' not in r:continue
   n['roots']+=1;vv=np.array([[z['y'][str(jj)][1] for jj in range(4)] for z in r['future']]).mean(0);val=lambda jj:float(vv[jj]) if jj>=0 else 0.
   for name in ('full_R','full_S'):
    a,b=r['plan'][name];o1=r['o1'][str(a)];o2=r['o2'][str(b)];M=r['keep'][name];E=empirical(a,o1[1],b,o2[1]);scores={int(t):v for t,v in r['sco'][name].items()}
    x=phi(r['goal'],r['opts'],r['q'],r['o0'],a,o1,b,o2,scores,M,E)
    if A is None:A=6*np.eye(len(x));rhs=np.zeros(len(x))
    n['branches']+=1
    if M==E:continue
    y=val(M)-val(E);n['disagree']+=1;n['model_better']+=y>0;n['emp_better']+=y<0;n['tie']+=y==0
    X.append(x);Y.append(y)
  if X:
   xx=np.stack(X);yy=np.asarray(Y);A+=.5*(xx.T@xx);rhs+=.5*(xx.T@yy);ys+=.5*sum(yy);weight+=.5*len(yy)
 w=np.linalg.solve(A,rhs);m=ys/weight if weight else 0.
 return Gate(w,m),dict(w=w,mean=m,A=A,b=rhs,n=n,ys=ys,weight=weight),hashes
def task(E,L,z,h,rng,pol,W,gate):
 v=E.start(h);c=L.task(z['x'][h],v['b'],v['g'],v['legal']);ep,bn,g=c.base.ep,c.st.b,c.st.g;B=ep.menu[bn]
 E.stage='first';E.log('issue_B',h,bn,codes(ep.menu));orig=E.play(h,-1,B);rf=E.ref(h,-1);r=dict(h=h,rt=v['rt'],g=g,bn=bn,first=[orig['sid'],rf['sid']],failed=not bool(facts(rf['bit'],orig['bit'],g)[2]))
 if not r['failed']:return r
 opts=pol.slate(orig['tr'],orig['sub'],g,v['legal'],rng)
 if not opts:return r
 s=pol.begin_failure(W,orig['tr'],g,opts);q=s.q;r.update(q=q,opts=opts)
 def trip(t,ops):
  b=E.play(h,t,B);r=E.ref(h,t);ee={v:xrun(E,h,t,ep,bn,*opts[v]) for v in sorted(set(ops))}
  return {v:effect(b,x,r,g,opts[v]) for v,x in ee.items()},[b['sid'],r['sid'],{v:x['sid'] for v,x in ee.items()}],[int(bool(b['bit']&g)),float(u(facts(r['bit'],b['bit'],g)))]
 E.stage='issue_diagnostic';E.log('query',h,opts,q);E.stage='diag';d,ids,_=trip(0,[q]);o0=d[q];a=s.after_diagnostic(o0)
 pp=s.case.p[q,:,o0[0]];p=pp[0]/pp.sum();ss=s.case.v@np.array([p,1-p]);ss[q]=.5*(ss[q]+o0[1]);old=int(np.argmax(ss))
 E.stage='first_proposal';E.log('first_nom',h,a,old);E.stage='first_whole';yy,first,_=trip(1,[a,old]);o1=yy[a];b=s.after_first_whole(o1)
 E.stage='allocation';E.log('second_nom',h,b,old);E.stage='second_whole';yy2,second,_=trip(2,[b,old]);o2=yy2[b];M=s.after_second_whole(o2);scores={jj:float(s.scores()[jj]) for jj in set([a,b])};dec,adv=gate.select(g,opts,q,o0,a,o1,b,o2,scores,M);dec['old_repeat']=old if yy[old][1]+yy2[old][1]>0 else -1
 E.stage='locked';E.log('lock',h,dec,adv);E.stage='held';fu=[]
 for t in range(3,11):
  fy,fi,base=trip(t,range(4));fu.append(dict(y=fy,ids=fi,base=base))
 r.update(diag=ids,o0=o0,a=a,b=b,old=old,o1=yy,o2=yy2,first_trial=first,second_trial=second,scores=scores,adv=adv,keep=dec,future=fu)
 return r
def worker(args):
 i,out,wire=args;md=out/'models'/str(i);md.mkdir();gates={};models={};meta={};start=time.monotonic()
 for k in 'UT':
  gates[k],z,hs=train(i,k,V8/'formal1'/'capture'/str(i));models[k]=Policy(V8/'feedback408',i,k)
  with (md/(k+'.npz')).open('xb') as f:np.savez_compressed(f,**{v:z[v] for v in ('w','mean','A','b','ys','weight')})
  meta[k]=z['n'];put(md/(k+'_history_hash.json'),hs)
 put(md/'frozen.json',meta);cfg=j(S4/'run1'/'start.json')['cfg'];cfg['starts']['blind']=86140800000 if wire else 83140800000;cfg['seed']=408725 if wire else 408819
 W,lib,ip,early,late=sameC((cfg,out/'capture'),i,None);L={k:Learner(V5/'feedback_v405',i,k) for k in 'UT'};native=Counter();cnt=Counter();upst=Counter()
 for w in range(1 if wire else 6):
  rgs={k:np.random.default_rng(cfg['seed']+i*373889+w*86191+(k=='T')*11) for k in 'UT'}
  roots={k:rgs[k].choice(models[k].history,16,replace=False) for k in 'UT'};pol={k:models[k].prepare(v) for k,v in roots.items()}
  Z,_,d,up,us=W.panel('blind',w,84);upst.update(up);upst.update(us);put(d/'cards.json',roots);cc=Counter()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fout:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,b,'blind',w,early[k],late[k],fout);records=[]
    for hh in rgs[k].permutation(np.flatnonzero(z['reach']))[:3 if wire else 15]:
     r=task(E,L[k],z,int(hh),rgs[k],models[k],pol[k],gates[k]);records.append(r);cnt['ordinary']+=1;cnt['failed']+=r['failed'];cnt['eligible']+='q' in r
    put(d/(k+'_cases.json'),records);cc.update(E.ct)
  put(d/'usage.json',dict(native=cc,up=up,aux=us));native.update(cc)
 return dict(i=i,training=meta,counts=cnt,native=native,screen=upst,wall=time.monotonic()-start)
def main():
 wire=sys.argv[1]=='wire';assert sys.argv[1] in ('wire','formal');out=P/sys.argv[2];out.mkdir();(out/'models').mkdir();(out/'capture').mkdir();ids=[2] if wire else list(range(8));start=time.monotonic()
 put(out/'start.json',dict(sources=ids,sha={p.name:sha(p) for p in (P/'PROTOCOL.md',P/'leave408.py',Path(__file__),V8/'portable408.py',V8/'decision408.py')},parent=j(V8/'formal1'/'start.json')['sha']))
 with ProcessPoolExecutor(len(ids)) as ex:res=list(ex.map(worker,[(i,out,wire) for i in ids]))
 put(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,workers=res));print([(z['i'],z['counts']) for z in res])
if __name__=='__main__':main()

