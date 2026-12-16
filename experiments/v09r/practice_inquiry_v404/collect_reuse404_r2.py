from native404 import *
from native_component403 import xrun,totalu
from adaptive404 import receipt
from reuse404 import Bank
from concurrent.futures import ProcessPoolExecutor
def makebank(args):
 i,main,wire=args;home=main/str(i);lim=5 if wire else j(home/'min10.json')['U']['waves'];seen={k:set() for k in 'UT'};rows={k:[] for k in 'UT'};total=Counter()
 for w in range(lim):
  p=home/(f'{w:03}_practice')
  with np.load(p/'public_before.npz') as z:
   for k in 'UT':
    for r in j(p/(k+'_cases.json'))['samples']:
     total['ordinary']+=1
     if 'q' not in r:continue
     total['eligible']+=1;n='active';sl=r['nom'][n]
     if sl not in (2,3):continue
     idx=r['loc'][n];u,a,b=r['actions'][idx];parent=0 if sl==2 else r['j']
     if sl==3:a,b=b,a
     support=int(r['keep'][n]==sl);cf=r['con'][n]['Y'];t=r['second'][str(r['q'][n])] if idx==r['q'][n] else r['first_test'];rv=receipt(t,r['sg']);delta=rv[sl+2]-(rv[3] if sl==3 else 0.)
     ft=[support,float(cf[1]-cf[0]),r['mu'][n],r['margin'][n],r['selected'][n][0],float(np.all(rv[:3]==3)),float(delta),int(r['seen']==r['sg']),int(r['sg0']==r['sg']),int(sl==3)];h=r['h'];rt=int(z[k+'_ids'][h]);assert rt==r['root'] and rt not in seen[k];seen[k].add(rt);total['nominated_edits']+=1;total['retained_edits']+=support
     rows[k].append(dict(root=rt,w=w,x=z[k+'_x'][h].copy(),g=r['g'],key=(parent,u,a,b),f=ft))
 return {k:Bank(a) for k,a in rows.items()},dict(waves=lim,total=total,donors={k:len(v) for k,v in rows.items()})
def wtask(args):
 i,c,out,ph,sp,wire,banks,fit,accepted=args;W,lib,ip,early,late=sameC((c,out),i,None);ag={k:Agent.load(PRE/'feedback_v403'/str(i)/k) for k in 'UT'};sn=pk(PRE/'run1'/str(i)/'min10.pkl');total=Counter();others=Counter()
 for w in range((1 if wire else sp['phases'][ph])):
  Z,_,d,vv,uu=W.panel(ph,w,sp['pool']);up=Counter(vv);up.update(uu);others.update(up);ct=Counter()
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fh:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,b,ph,w,early[k],late[k],fh);rng=np.random.default_rng(sp['seed']+w*91009+int(k=='T')+i*7757+{'practice':3,'trial':7707,'blind':61903}[ph]);rs=[]
    for hh in rng.permutation(np.flatnonzero(z['reach']))[:(8 if wire else sp['tasks'])]:
     h=int(hh);a=E.start(h);x=z['x'][h];ep,_,_,_=origin(E,h,ag[k],sn[k]['default'][0]);m=ep.menu;me=codes(m);es=banks[k].propose(x,a['g'],me,a['legal'],sp['max_recipes']);draw=int(rng.integers(len(es))) if es else 0
     if ph!='practice':
      picks=fit.choose(x,a['g'],i,k,me,es,draw)
      if ph=='blind':
       for n in ('rich','struct'):picks['admitted_'+n]=picks[n if accepted[f'{i}:{k}'][n]['admit'] else 'base']
     else:picks={}
     E.stage='ordinary_precommit';E.log('before_task',h,a['rt'],a['g'],me,es,picks,draw);obs=[]
     # Predeclared ordinary policy competition, independent of success/failure. Natural outcome t=-1 primary.
     for tape in (-1,0,1):
      E.stage='ordinary_precommitted_run';ref=E.ref(h,tape);ps=[E.play(h,tape,v) for v in m];ss=[xrun(E,h,tape,ep,v['p'],v['t'],v['a'],v['b']) for v in es];allv=ps+ss;obs.append(dict(t=tape,ref=ref['sid'],ids=[v['sid'] for v in allv],Y=[int(totalu(ref['bit'],v['bit'],a['g'])) for v in allv]))
     rs.append(dict(h=h,root=a['rt'],g=a['g'],menu=me,edits=es,draw=draw,picks=picks,outcomes=obs))
    put(d/(k+'_cases.json'),rs);ct.update(E.ct)
  put(d/'usage.json',dict(native=ct,up=up));total.update(ct)
 return dict(native=total,up=others)
def main():
 phase=sys.argv[1];out=P/sys.argv[2];out.mkdir();mainr=P/sys.argv[3];sp=j(P/'reuse_contract.json');wire='--wire' in sys.argv;S=[3] if wire else list(range(8));c=j(mainr/'start.json')['cfg'];c['starts'].update(sp['wire_starts' if wire else 'starts']);c['seed']=sp['seed'];files=['reuse_contract.json','reuse404.py',Path(__file__).name];put(out/'start.json',dict(phase=phase,cfg=c,sp=sp,sources=S,sha={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in files}));t=time.monotonic()
 if phase=='practice':
  banks={};mm={}
  for i in S:banks[i],mm[str(i)]=makebank((i,mainr,wire))
  save(out/'banks.pkl',banks);put(out/'banks.json',mm);fit=accept=None
 else:
  banks=pk(P/sys.argv[4]/'banks.pkl');fit=pk(P/sys.argv[5]/'model.pkl');accept=j(P/sys.argv[6]/'decision.json') if phase=='blind' else None
 with ProcessPoolExecutor(min(len(S),4)) as ex:results=list(ex.map(wtask,[(i,c,out,phase,sp,wire,banks[i],fit,accept) for i in S]))
 put(out/'exit.json',dict(complete=True,time=time.monotonic()-t,usage=results));print(results)
if __name__=='__main__':main()
