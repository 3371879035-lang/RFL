from pathlib import Path
import sys
P=Path(__file__).resolve().parent;A=P.parent;sys.path.insert(0,str(A))
from train407 import *
from learner407 import adapted
KEYS=('base','replay','precision','scalar','learned','learned_precision')
def curve(w,C,D,inv):return w+inv@C.T@np.linalg.solve(np.eye(len(C))+C@inv@C.T,D-C@w)
def prepare(i):
 parts,hs=histories(i);md=A/'formal1'/'models'/str(i)
 assert hs==j(md/'origin_hashes.json')
 with (md/'students_and_bank.pkl').open('rb') as f:cards=pickle.load(f)
 with (md/'final.pkl').open('rb') as f:tch=pickle.load(f)
 mem={}
 for k in 'UT':
  _,x,y=arr(parts[k][0]);w,roots,C,D=cards[k];assert np.allclose(w,warm(x,y))
  G=4*np.eye(x.shape[1])+x.T@x
  mem[k]=dict(w=w,roots=roots,x=x,y=y,C=C,D=D,teacher=tch[k],G=G,P=np.linalg.solve(G,np.eye(len(G))))
 return mem
def lesson(m,rng):
 w,x,y,roots,C,D=m['w'],m['x'],m['y'],m['roots'],m['C'],m['D'];ch=rng.choice(len(roots),16,replace=False);C=C[ch];D=D[ch];perms=[rng.permutation(16) for _ in range(6)]
 students,ff,sc=courses(w,C,D,perms);vals=m['teacher'].score(ff);chosen=int(np.argmax(vals));l,r=perms[chosen].reshape(8,2).T
 def mix(Q):return np.vstack(((Q[l]+Q[r])*.5,(Q[l]-Q[r])*np.sqrt(.75)))
 prec=curve(w,C,D,m['P']);joined=np.linalg.solve(m['G']+C.T@C,x.T@y+C.T@D);err=float(np.max(abs(prec-joined)));assert err<1e-9
 dn=students[1]-w;scale=np.linalg.norm(x@(prec-w))/np.linalg.norm(x@dn);scalar=w+scale*dn
 assert np.allclose(np.linalg.norm(x@(scalar-w)),np.linalg.norm(x@(prec-w)))
 ws=dict(zip(KEYS,[w,students[1],prec,scalar,students[chosen+2],curve(w,mix(C),mix(D),m['P'])]))
 return ws,dict(roots=roots[ch],perms=perms,chosen=chosen,scores=vals,scalar_scale=scale,pooled_error=err)
def root(E,L,z,h,rng,ws):
 v=E.start(h);c=L.task(z['x'][h],v['b'],v['g'],v['legal']);ep,bn,g=c.base.ep,c.st.b,c.st.g;B=ep.menu[bn]
 E.stage='first';E.log('issue_B',h,bn,codes(ep.menu));before=E.play(h,-1,B);ref=E.ref(h,-1);rec=dict(h=h,root=v['rt'],g=g,first=[before['sid'],ref['sid']],failed=not bool(facts(ref['bit'],before['bit'],g)[2]))
 if not rec['failed']:return rec
 opts,X=programs(before,v['legal'],g,ws['base'],rng);rec['opts']=opts
 if not opts:return rec
 pred={n:model(w,X) for n,w in ws.items()};qs={n:question(v[0]) for n,v in pred.items()};E.stage='precommit';E.log('issue_diagnostic',h,opts,qs,{n:v[0][-1].mean(0) for n,v in pred.items()})
 def trip(tape,actions):
  b=E.play(h,tape,B);r=E.ref(h,tape);ed={q:xrun(E,h,tape,ep,bn,*opts[q]) for q in sorted(set(actions))}
  yy={q:effect(b,v,r,g,opts[q]) for q,v in ed.items()}
  return yy,[b['sid'],r['sid'],{q:v['sid'] for q,v in ed.items()}],[int(bool(b['bit']&g)),float(u(facts(r['bit'],b['bit'],g)))]
 E.stage='one_diagnostic';obs,probe,_=trip(0,qs.values());per={}
 for n,(p,mu) in pred.items():
  q=qs[n];w,post,nom,old=after(p,mu,q,obs[q]);per[n]=dict(q=q,w=w,pre=p[-1].mean(0),post=post,nom=nom,without=old)
 E.stage='nominate';E.log('issue_whole',h,{k:[r['nom'],r['post']] for k,r in per.items()});E.stage='confirm';co,con,_=trip(1,[r['nom'] for r in per.values()])
 for r in per.values():r['keep']=bool(co[r['nom']][1]>0)
 E.stage='locked';E.log('lock',h,{k:r['keep'] for k,r in per.items()});E.stage='external_exam';future=[]
 for t in (2,3,4):
  y,ids,bb=trip(t,range(5));future.append(dict(y=y,ids=ids,base=bb))
 truth=[q['y'][4][0] for q in future]
 for p in per.values():p['before_loss']=brier(p['pre'],truth);p['loss']=brier(p['post'],truth)
 rec.update(probe=probe,observed=obs,confirm=con,confirmed=co,students=per,future=future);return rec
def child(args):
 i,out,wire=args;st=time.monotonic();cfg=j(S4/'run1'/'start.json')['cfg'];cfg['starts']['blind']=67140700000 if wire else 64740700000;cfg['seed']=407731 if wire else 407688
 W,lib,ip,early,late=sameC((cfg,out/'capture'),i,None);L={k:Learner(V5/'feedback_v405',i,k) for k in 'UT'};mem=prepare(i);native=Counter();screen=Counter();count=Counter()
 for w in range(1 if wire else 3):
  rgs={k:np.random.default_rng(cfg['seed']+i*51733+w*365983+(k=='T')) for k in 'UT'}
  made={k:lesson(mem[k],rgs[k]) for k in 'UT'};Z,_,d,up,us=W.panel('blind',w,84);screen.update(up);screen.update(us);put(d/'issued_courses.json',{k:a[1] for k,a in made.items()})
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,b,'blind',w,early[k],late[k],f)
    rr=[root(E,L[k],z,int(h),rgs[k],made[k][0]) for h in rgs[k].permutation(np.flatnonzero(z['reach']))[:3 if wire else 15]]
    put(d/(k+'_cases.json'),rr);native.update(E.ct);count['ordinary']+=len(rr);count['failed']+=sum(r['failed'] for r in rr);count['eligible']+=sum('students' in r for r in rr)
 return dict(i=i,counts=count,native=native,screen=screen,wall=time.monotonic()-st)
def mainb():
 wire=sys.argv[1]=='wire';assert sys.argv[1] in ('wire','formal');out=P/sys.argv[2];out.mkdir();(out/'capture').mkdir();ids=[2] if wire else list(range(8));start=time.monotonic()
 put(out/'start.json',dict(hashes={s:sha(p) for s,p in [('protocol',P/'PROTOCOL.md'),('runner',Path(__file__)),('V407',A/'train407.py'),('learner',A/'learner407.py')]},sources=ids))
 with ProcessPoolExecutor(len(ids)) as ex:res=list(ex.map(child,[(i,out,wire) for i in ids]))
 put(out/'exit.json',dict(workers=res,wall=time.monotonic()-start,complete=True));print([(r['i'],r['counts']) for r in res])
if __name__=='__main__':mainb()

