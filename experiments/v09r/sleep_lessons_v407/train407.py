from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;P6=HERE.parent/'practice_proposal_v406';sys.path.insert(0,str(P6))
from run406 import sameC,V,Board,S4,xrun,codes,put,j,np,facts,u,Learner,V5,options
from learner407 import design,flatten,effect,warm,model,question,after,brier,courses,Teacher
import gzip,json,hashlib,time,pickle,platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):
 with p.open('xb') as f:pickle.dump(obj,f,protocol=5)
def receipts(v):
 if v[2]=='ref':return dict(bit=v[6][7],tr=v[6][8])
 if v[2]=='episode':return dict(bit=v[8],tr=v[9],sub=v[10])
 return dict(bit=v[11],tr=v[12],sub=v[13])
def histories(i):
 parts={k:[[],[]] for k in 'UT'};src=P6/'target1'/'capture'/str(i);hs={}
 for w in range(24):
  d=src/f'{w:03}_practice';raw=d/'native.jsonl.gz';hs[str(raw.relative_to(src))]=sha(raw)
  with gzip.open(raw,'rt',encoding='utf8') as f:
   nat={(a[0],a[3]):a for row in f if (a:=json.loads(row))[2] in ('episode','edit','ref')}
  for k in 'UT':
   path=d/(k+'_cases.json');hs[str(path.relative_to(src))]=sha(path)
   for a in j(path):
    if not a['failed']:continue
    get=lambda n:nat[k,n]
    tr=receipts(get(a['first'][0]))['tr'];opt=a['option'];eff=[]
    for tape,ids in zip((-1,0),a['trials']):
     b,r,e=map(get,ids);assert b[4:6]==r[4:6]==e[4:6]==[a['h'],tape] and e[7:10]==opt
     v=effect(receipts(b),receipts(e),receipts(r),a['g'],opt);eff.append(v)
    assert [o[1] for o in eff]==a['labels']
    parts[k][int(w>=12)].append((a['rt'],design(tr,a['g'],[opt])[0],flatten(eff)))
 return parts,hs
def arr(data):
 roots,X,Y=zip(*data);assert len(set(roots))==len(roots)
 return np.asarray(roots),np.stack(X),np.stack(Y)
def programs(before,leg,g,W,rng):
 opt=options(before,leg)
 if len(opt)<5:return [],None
 X=design(before['tr'],g,opt);sent=int(rng.integers(len(opt)));rem=[i for i in range(len(opt)) if i!=sent];_,v=model(W,X);selected=[]
 for head in (0,1):
  j=max(rem,key=lambda i:v[i,head]);selected.append(j);rem.remove(j)
 selected+=list(map(int,rng.choice(rem,2,replace=False)));idx=selected+[sent]
 return [opt[j] for j in idx],X[idx]
def one(E,L,z,h,k,rng,Ws,F,simp,score,trn):
 v=E.start(h);c=L.task(z['x'][h],v['b'],v['g'],v['legal']);ep,bn,g=c.base.ep,c.st.b,c.st.g;B=ep.menu[bn]
 E.stage='first';E.log('issue_B',h,bn,codes(ep.menu));before=E.play(h,-1,B);rf0=E.ref(h,-1)
 failed=not bool(facts(rf0['bit'],before['bit'],g)[2]);rec=dict(h=h,root=v['rt'],g=g,b=bn,first=[before['sid'],rf0['sid']],failed=failed)
 if not failed:return rec,None
 opts,X=programs(before,v['legal'],g,Ws[0],rng);rec['opts']=opts
 if not opts:return rec,None
 # Uniformly assigned course; do not observe the rewards of courses not deployed during teaching.
 rand=int(rng.integers(6));names={'none':0,'plain':1,'random':rand+2,'rule':int(np.argmax(simp))+2,'learned':int(np.argmax(score))+2}
 ids=[1,rand+2] if trn else list(range(8));rec['arms']={s:n for s,n in names.items() if not trn or s in ('plain','random')}
 feat=F[rand];pred={s:model(Ws[s],X) for s in ids};qs={s:question(pred[s][0]) for s in ids}
 E.stage='precommit';E.log('issue_diagnostic',h,opts,rec['arms'],qs,{s:pred[s][0][-1].mean(0) for s in ids})
 def run(tape,to):
  b=E.play(h,tape,B);r=E.ref(h,tape);ee={q:xrun(E,h,tape,ep,bn,*opts[q]) for q in sorted(set(to))}
  vals={q:effect(b,e,r,g,opts[q]) for q,e in ee.items()}
  return vals,[b['sid'],r['sid'],{q:e['sid'] for q,e in ee.items()}],[int(bool(b['bit']&g)),float(u(facts(r['bit'],b['bit'],g)))]
 E.stage='one_diagnostic';obs,probe,_=run(0,qs.values());per={}
 for s,(p,vv) in pred.items():
  q=qs[s];w,post,nom,old=after(p,vv,q,obs[q])
  per[s]=dict(q=q,pre=p[-1].mean(0),hyp=p[q,:,obs[q][0]],w=w,post=post,nom=nom,without=old)
 E.stage='nominate';E.log('issue_whole',h,{s:(r['nom'],r['post']) for s,r in per.items()})
 E.stage='confirm';co,confirm,_=run(1,[r['nom'] for r in per.values()])
 for r in per.values():r['keep']=bool(co[r['nom']][1]>0)
 E.stage='locked';E.log('lock',h,{s:r['keep'] for s,r in per.items()})
 E.stage='external_exam';future=[]
 for t in (2,3,4):
  yy,ref,base=run(t,[4] if trn else range(5));future.append(dict(y=yy,ids=ref,base=base))
 truth=[a['y'][4][0] for a in future]
 for r in per.values():
  r['before_loss']=brier(r['pre'],truth);r['loss']=brier(r['post'],truth)
 rec.update(students=per,probe=probe,observed=obs,confirm=confirm,confirmed=co,future=future)
 gain=per[1]['loss']-per[rand+2]['loss']
 return rec,(feat,gain)
def worker(args):
 i,out,wire=args;west=time.monotonic();cfg=j(S4/'run1'/'start.json')['cfg']
 cfg['starts'].update(practice=40207000000 if wire else 38107000000,blind=41207000000 if wire else 39107000000);cfg['seed']=407129 if wire else 407953
 W,lib,ip,early,late=sameC((cfg,out/'capture'),i,None);L={k:Learner(V5/'feedback_v405',i,k) for k in 'UT'};parts,hs=histories(i)
 state={};md=out/'models'/str(i);md.mkdir();info={};sample={}
 for k in 'UT':
  aa,A,Y=arr(parts[k][0]);bb,C,D=arr(parts[k][1]);assert set(aa).isdisjoint(bb)
  base=warm(A,Y);state[k]=(base,bb,C,D);_,f,_=courses(base,C[:16],D[:16],[np.arange(16)]);sample[k]=Teacher(f.shape[1]);info[k]=[len(A),len(C)]
 put(md/'origin_hashes.json',hs);save(md/'students_and_bank.pkl',state)
 def snap(tag,w,t):
  save(md/(tag+'.pkl'),sample);put(md/(tag+'.json'),{'waves':w,'fit_wall':t,'n':{k:o.n for k,o in sample.items()}})
 ticks=set();w=0;st=time.monotonic();totals={};phys={};scr={}
 for ph in ('practice','blind'):
  trn=ph=='practice';w=0;cost=Counter();screen=Counter();ns=Counter()
  while True:
   rngs={k:np.random.default_rng(cfg['seed']+i*1956431+(k=='T')*9659+w*32173+int(not trn)*165100138) for k in 'UT'}
   # Build and score all courses before drawing the new recipient panel.
   lock={};bank={}
   for k,rng in rngs.items():
    w0,roots,C,D=state[k];chosen=rng.choice(len(C),16,replace=False);pm=[rng.permutation(16) for _ in range(6)];Ws,F,sc=courses(w0,C[chosen],D[chosen],pm);v=sample[k].score(F)
    lock[k]=dict(roots=roots[chosen],permutations=pm,features=F,heuristic=sc,forecast=v,teacher_count=sample[k].n);bank[k]=Ws,F,sc,v
   Z,_,dp,up,us=W.panel(ph,w,84);screen.update(up);screen.update(us);put(dp/'issued_courses.json',lock);cc=Counter()
   with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as outstream:
    for k,rng in rngs.items():
     z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,b,ph,w,early[k],late[k],outstream);candidates=rng.permutation(np.flatnonzero(z['reach']))[:(3 if wire else 10 if trn else 15)];hist=[];features=[];ys=[]
     for hh in candidates:
      rec,teaching=one(E,L[k],z,int(hh),k,rng,*bank[k],trn);hist.append(rec);ns['roots']+=1;ns['failed']+=rec['failed'];ns['eligible']+=teaching is not None
      if trn and teaching is not None:features.append(teaching[0]);ys.append(teaching[1])
     put(dp/(k+'_cases.json'),hist);cc.update(E.ct)
     if trn:sample[k].add_wave(features,ys)
   put(dp/'usage407.json',dict(physical=cc,up=up,us=us));cost.update(cc);w+=1
   dt=time.monotonic()-st
   if trn:
    for t in (600,1200):
     if dt>=t and t not in ticks:snap('min'+str(t//60),w,dt);ticks.add(t)
    if (w>=2 if wire else dt>=1800 or w>=1500):break
   elif w>=(1 if wire else 8):break
  if trn:snap('final',w,time.monotonic()-st);train_sec=time.monotonic()-st
  totals[ph]={**ns,'waves':w};phys[ph]=cost;scr[ph]=screen
 rec=dict(source=i,histories=info,teaching_seconds=train_sec,wall=time.monotonic()-west,counts=totals,native=phys,screen=scr)
 put(md/'exit.json',rec);return rec
def main():
 mode,name=sys.argv[1:3];assert mode in ('wire','formal');wire=mode=='wire';out=HERE/name;out.mkdir();(out/'capture').mkdir();(out/'models').mkdir();ids=[2] if wire else list(range(8))
 put(out/'start.json',dict(mode=mode,sources=ids,files={p.name:sha(p) for p in [HERE/'PROTOCOL.md',HERE/'learner407.py',HERE/'train407.py',P6/'run406.py',P6/'next406.py',P6/'propose406.py']},python=platform.python_version(),numpy=np.__version__,seconds=0 if wire else 1800));st=time.monotonic()
 with ProcessPoolExecutor(max_workers=len(ids)) as ex:R=list(ex.map(worker,[(i,out,wire) for i in ids]))
 put(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=R));print([(r['source'],r['teaching_seconds'],r['counts']) for r in R],flush=True)
if __name__=='__main__':main()

