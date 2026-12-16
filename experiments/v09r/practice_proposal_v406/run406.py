from pathlib import Path
import sys,os,json,gzip,time,pickle,hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
P6=Path(__file__).resolve().parent;V5=P6.parent/'practice_value_v405';sys.path.insert(0,str(V5))
from bridge405 import sameC,V,Board,S4,xrun,codes,put,j,np,facts,u
from session405 import Learner
from propose406 import Evidence,options
NAMES=('local','history','uniform','archive')
def fit(i,run,total):
 e={k:Evidence() for k in 'UT'};src=j(run/'start.json');prev=V5/src['original_capture'];n=total['prior_complete_waves']
 dd=[prev/str(i)/f'{w:03}_practice' for w in range(n)]+[run/str(i)/f'{w:03}_practice' for w in range(n,total['training'])]
 for d in dd:
  items=[]
  for k in 'UT':
   for a in j(d/(k+'_cases.json'))['records']:
    q=a['groups']['feedback']
    if q['paired'] and q['obs'][2] and not q['obs'][0][1][2]:
     s=q['extra'];z=a['edit'];items.append((k,a['goal'],s[1],s[2],s[3],z['t'],z['a'],z['b'],q['obs'][0]))
  if not items:continue
  need={(k,id) for k,g,p,b,r,*_ in items for id in (p,b,r)};D={}
  with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
   for line in f:
    v=json.loads(line)
    if v[2] in ('episode','edit','ref') and (v[0],v[3]) in need:D[v[0],v[3]]=v
  for k,g,p,b,r,t,a,to,Y in items:
   pp,ee,rr=D[k,p],D[k,b],D[k,r];assert pp[2]=='episode' and ee[2]=='edit' and rr[2]=='ref' and pp[4:6]==ee[4:6]==rr[4:6] and ee[10] and pp[10][t]==a and ee[7:10]==[t,a,to]
   py=facts(rr[6][7],pp[8],g);ey=facts(rr[6][7],ee[11],g);assert np.array_equal(py,Y[1]) and np.array_equal(ey,Y[2])
   e[k].observe(pp[9],g,t,a,to,float(u(ey)-u(py)))
 for v in e.values():v.seal()
 return e
def worker(arg):
 i,out,run,model,wire,staff=arg;start=time.monotonic();D=out/str(i);D.mkdir();brain=fit(i,run,staff);fitsec=time.monotonic()-start
 with (D/'proposals.pkl').open('xb') as f:pickle.dump(brain,f,protocol=5)
 cfg=j(S4/'run1'/'start.json')['cfg'];cfg['starts']['blind']=26906000000 if wire else 27506000000;cfg['seed']=406740 if wire else 406881
 W,lib,ip,early,late=sameC((cfg,out/'capture'),i,None);L={k:Learner(model,i,k) for k in 'UT'};ct=Counter();screen=Counter()
 for w in range(1 if wire else 2):
  Z,_,d,uu,vv=W.panel('blind',w,84);cnt=Counter();screen.update(uu);screen.update(vv)
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,b,'blind',w,early[k],late[k],f);rng=np.random.default_rng(cfg['seed']+w*33997+i*937+(k=='T'));rs=rng.permutation(np.flatnonzero(z['reach']))[:3 if wire else 10];data=[]
    for hh in rs:
     h=int(hh);v=E.start(h);c=L[k].task(z['x'][h],v['b'],v['g'],v['legal']);st=c.st;ep=c.base.ep;g=st.g;B=ep.menu[st.b]
     E.stage='common_first';E.log('issue_first',h,st.b);before=E.play(h,-1,B);rr=E.ref(h,-1);Y=facts(rr['bit'],before['bit'],g)
     rec=dict(h=h,rt=v['rt'],g=g,base=st.b,menu=codes(ep.menu),first=[before['sid'],rr['sid']],failed=not bool(Y[2]))
     if rec['failed']:
      opts=options(before,v['legal']);assert opts
      enc={};pred={};seen={}
      for role,flag in [('local',1),('history',0)]:
       x,p=brain[k].choose(before['tr'],g,opts,flag);enc[role]=[st.b,*x];pred[role]=p
      enc['uniform']=[st.b,*opts[int(rng.integers(len(opts)))]];old=st.z
      enc['archive']=[st.p,old['t'],old['a'],old['b']] if old else None
      for s,tup in enc.items():seen[s]=int(brain[k].seen.get((g,*tup[1:]),0)) if tup else 0
      def group(tape):
       base=E.play(h,tape,B);ref=E.ref(h,tape);raw={s:(xrun(E,h,tape,ep,*tup) if tup else base) for s,tup in enc.items()};return base,ref,raw
      E.stage='make_hypotheses';E.log('propose_all',h,enc,pred);E.stage='one_real_whole_trial';base,ref,raw=group(0);uy=float(u(facts(ref['bit'],base['bit'],g)));adopt={s:bool(float(u(facts(ref['bit'],m['bit'],g)))>uy) for s,m in raw.items()}
      pilot=[base['sid'],ref['sid'],{s:x['sid'] for s,x in raw.items()}];E.stage='before_future';E.log('lock_all',h,adopt);F=[]
      for t in range(1,5):
       E.stage='held';bb,rf,raw=group(t);F.append([bb['sid'],rf['sid'],{s:x['sid'] for s,x in raw.items()}])
      rec.update(variants=enc,predictions=pred,seen=seen,opts=len(opts),pilot=pilot,kept=adopt,future=F,legal=list(v['legal']))
     data.append(rec)
    put(d/(k+'_cases.json'),data);cnt.update(E.ct)
   put(d/'usage406.json',dict(native=cnt));ct.update(cnt)
 return dict(source=i,examples={k:b.n for k,b in brain.items()},fit_seconds=fitsec,native=ct,screen=screen)
def main():
 out=P6/sys.argv[1];run=V5/sys.argv[2];model=V5/sys.argv[3];wire='--wire' in sys.argv;workers=j(run/'exit.json')['workers'];assert j(run/'exit.json')['complete'];out.mkdir();(out/'capture').mkdir();start=time.monotonic()
 put(out/'start.json',dict(training=run.name,model=model.name,method={n:hashlib.sha256((P6/n).read_bytes()).hexdigest() for n in ('PROBE.md','propose406.py','run406.py')},wire=wire))
 with ProcessPoolExecutor(min(len(workers),5)) as ex:res=list(ex.map(worker,[(r['source'],out,run,model,wire,r) for r in workers]))
 put(out/'exit.json',dict(complete=True,workers=res,wall=time.monotonic()-start));print([(r['source'],r['examples']) for r in res])
if __name__=='__main__':main()

