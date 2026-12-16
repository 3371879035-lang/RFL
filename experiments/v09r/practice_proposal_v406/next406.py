from run406 import *
from propose406 import features
METHODS=('same','next','uniform','archive','old')
def predict(m,tr,g,x):
 t,a,b=x;k=(1,a,b);return float(features(tr,t,g,1)@m.W[k]) if k in m.W else 0.
def sub(args):
 i,out,model,wire=args;cfg=j(S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=31106000000 if wire else 28706000000,blind=31706000000 if wire else 29306000000);cfg['seed']=406776 if wire else 406903
 W,lib,ip,early,late=sameC((cfg,out/'capture'),i,None);L={k:Learner(model,i,k) for k in 'UT'}
 with (P6/'full1'/str(i)/'proposals.pkl').open('rb') as f:old=pickle.load(f)
 heads={k:{m:Evidence() for m in ('same','next')} for k in 'UT'};counts=Counter();screen=Counter()
 for phase,nw in [('practice',1 if wire else 24),('blind',1 if wire else 3)]:
  trn=phase=='practice'
  if not trn:
   for v in heads.values():
    for m in v.values():m.seal()
   (out/str(i)).mkdir()
   with (out/str(i)/'heads.pkl').open('xb') as f:pickle.dump(heads,f,protocol=5)
  for w in range(nw):
   Z,_,d,up,us=W.panel(phase,w,84);screen.update(up);screen.update(us);cnt=Counter()
   with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    for k in 'UT':
     z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,b,phase,w,early[k],late[k],f);rng=np.random.default_rng(cfg['seed']+i*641+w*31541+int(k=='T')+int(not trn)*83299);rs=rng.permutation(np.flatnonzero(z['reach']))[:3 if wire else 12];data=[]
     for hh in rs:
      h=int(hh);v=E.start(h);c=L[k].task(z['x'][h],v['b'],v['g'],v['legal']);st=c.st;ep=c.base.ep;g=st.g;bn=st.b;B=ep.menu[bn];E.stage='common_first';E.log('issue_first',h,bn)
      before=E.play(h,-1,B);rr=E.ref(h,-1);Y=facts(rr['bit'],before['bit'],g);rec=dict(h=h,rt=v['rt'],g=g,base=bn,menu=codes(ep.menu),first=[before['sid'],rr['sid']],failed=not bool(Y[2]))
      if rec['failed']:
       opts=options(before,v['legal']);x=opts[int(rng.integers(len(opts)))];assert opts
       if trn:
        E.stage='one_random_hypothesis';E.log('issue_random',h,list(x));T=[];y=[]
        for tape in (-1,0):
         base=E.play(h,tape,B);ref=E.ref(h,tape);probe=xrun(E,h,tape,ep,bn,*x);diff=float(u(facts(ref['bit'],probe['bit'],g))-u(facts(ref['bit'],base['bit'],g)));T.append([base['sid'],ref['sid'],probe['sid']]);y.append(diff)
        for m,dy in zip(('same','next'),y):heads[k][m].observe(before['tr'],g,*x,dy)
        rec.update(option=list(x),trials=T,labels=y,legal=list(v['legal']))
       else:
        models=dict(heads[k],old=old[k]);enc={};pred={};rndpred={};seen={}
        for s,m in models.items():
         sel,avg=m.choose(before['tr'],g,opts,1);enc[s]=[bn,*sel];pred[s]=avg;rndpred[s]=predict(m,before['tr'],g,x)
        enc['uniform']=[bn,*x];arc=st.z;enc['archive']=[st.p,arc['t'],arc['a'],arc['b']] if arc else None
        for s,tup in enc.items():seen[s]=int(heads[k]['next'].seen.get((g,*tup[1:]),0)) if tup else 0
        E.stage='make_hypotheses';E.log('propose_all',h,enc,pred,rndpred)
        def trip(tape):
         base=E.play(h,tape,B);ref=E.ref(h,tape);raw={s:(xrun(E,h,tape,ep,*tup) if tup else base) for s,tup in enc.items()};return base,ref,raw,[base['sid'],ref['sid'],{s:ro['sid'] for s,ro in raw.items()}]
        E.stage='one_real_whole_trial';base,ref,raw,pilot=trip(0);uy=float(u(facts(ref['bit'],base['bit'],g)));adopt={s:bool(float(u(facts(ref['bit'],m['bit'],g)))>uy) for s,m in raw.items()};E.stage='before_future';E.log('lock_all',h,adopt);E.stage='held';F=[trip(t)[3] for t in range(1,5)]
        rec.update(variants=enc,predictions=pred,random_prediction=rndpred,seen=seen,opts=len(opts),pilot=pilot,kept=adopt,future=F,legal=list(v['legal']))
      data.append(rec)
     put(d/(k+'_cases.json'),data);cnt.update(E.ct)
    put(d/'usage406.json',dict(native=cnt));counts.update(cnt)
 return dict(source=i,examples={k:m['next'].n for k,m in heads.items()},native=counts,screen=screen)
def main():
 wire=sys.argv[1]=='wire';assert sys.argv[1] in ('wire','formal');out=P6/('target_wire' if wire else 'target1');out.mkdir();(out/'capture').mkdir();S=[2] if wire else list(range(8));model=V5/'feedback_v405';start=time.monotonic()
 put(out/'start.json',dict(sources=S,wire=wire,inputs={f:hashlib.sha256((P6/f).read_bytes()).hexdigest() for f in ('NEXT_TARGET.md','next406.py','propose406.py','run406.py')}))
 with ProcessPoolExecutor(min(8,len(S))) as ex:R=list(ex.map(sub,[(i,out,model,wire) for i in S]))
 put(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,workers=R));print([(r['source'],r['examples']) for r in R])
if __name__=='__main__':main()

