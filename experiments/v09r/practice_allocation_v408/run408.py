from pathlib import Path
import sys,os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
P=Path(__file__).resolve().parent;V7=P.parent/'sleep_lessons_v407';sys.path.insert(0,str(V7))
from train407 import sameC,V,Board,S4,xrun,codes,put,j,np,facts,u,Learner,V5,programs,effect,model,question,sha
from decision408 import Case,Mind,other,emp,keep
import time,gzip,json,hashlib,platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
BANK=V7/'prior_precision'/'feedback407b';GROUPS=('old_once','old_repeat','new_empirical','repeat','switch','coin','constant','adaptive','end_only')
def bank(i,k):
 f=BANK/f'{i}_{k}.npz';g=BANK/f'{i}_{k}_inverse.npy'
 with np.load(f,allow_pickle=False) as a:s=tuple(a[key] for key in ('warm','history','X','Y'))
 return (*s,np.load(g,allow_pickle=False)),{p.name:sha(p) for p in (f,g)}
def issue(card,rng):
 w,roots,x,y,g=card;idx=rng.choice(len(x),16,replace=False);c=x[idx];d=y[idx]
 return w+g@c.T@np.linalg.solve(np.eye(16)+c@g@c.T,d-c@w),roots[idx]
def snap(folder,name,minds,counts):
 vals={}
 for (k,m),a in minds.items():
  for z in ('read','route'):
   f=getattr(a,z);v=k+'_'+m+'_'+z+'_'
   for n in ('A','b','w','n','total'):vals[v+n]=getattr(f,n)
  vals[k+'_'+m+'_dy']=a.dy;vals[k+'_'+m+'_nr']=a.nr
 with (folder/(name+'.npz')).open('xb') as f:np.savez_compressed(f,**vals)
 put(folder/(name+'.json'),counts)
def act(E,L,z,h,rng,oldW,W,minds,phase,k):
 v=E.start(h);c=L.task(z['x'][h],v['b'],v['g'],v['legal']);ep,bn,g=c.base.ep,c.st.b,c.st.g;B=ep.menu[bn]
 E.stage='first';E.log('issue_B',h,bn,codes(ep.menu));old=E.play(h,-1,B);ref=E.ref(h,-1)
 r=dict(h=h,rt=v['rt'],goal=g,bn=bn,first=[old['sid'],ref['sid']],failed=not bool(facts(ref['bit'],old['bit'],g)[2]))
 if not r['failed']:return r,None
 opts,X=programs(old,v['legal'],g,oldW,rng)
 if not opts:return r,None
 p,vu=model(W,X);q=question(p);opts=opts[:4];cs=Case(X,p,vu,opts,q);m={tag:minds[k,tag] for tag in ('full','end')}
 E.stage='issue_diagnostic';E.log('query',h,opts,q);r.update(opts=opts,q=q)
 def run(t,choices):
  a=E.play(h,t,B);rr=E.ref(h,t);ee={l:xrun(E,h,t,ep,bn,*opts[l]) for l in sorted(set(choices))}
  return {l:effect(a,e,rr,g,opts[l]) for l,e in ee.items()},[a['sid'],rr['sid'],{l:e['sid'] for l,e in ee.items()}],[int(bool(a['bit']&g)),float(u(facts(rr['bit'],a['bit'],g)))]
 E.stage='diagnose';zz,diag,_=run(0,[q]);o0=zz[q];h0=[(q,o0)];r.update(diag=diag,o0=o0)
 pc=p[q,:,o0[0]];wt=pc[0]/pc.sum();legacy=vu[:4]@np.array([wt,1-wt]);legacy[q]=.5*(legacy[q]+o0[1]);oldnom=int(np.argmax(legacy))
 ranked={tag:cs.ranking(h0,me.read,tag=='full') for tag,me in m.items()}
 if phase=='practice':
  mix=int(rng.integers(2));aa={'explore':int(rng.integers(4)) if mix else oldnom};r['first_random']=mix
 else:
  aa={tag:int(np.argmax(a)) for tag,a in ranked.items()}
  if phase=='blind':aa['old']=oldnom
 E.stage='issue_whole';E.log('first_proposal',h,aa,oldnom);r['aa']=aa;r['oldnom']=oldnom
 E.stage='confirm_first';obs1,step1,_=run(1,aa.values());r.update(step1=step1,o1=obs1);alt={};feature={};h1={};second={};alloc={};glob={}
 for name,a in aa.items():
  h1[name]=h0+[(a,obs1[a])]
  if name=='explore':
   perturb=int(rng.integers(2));alt[name]=int(rng.choice([j0 for j0 in range(4) if j0!=a])) if perturb else other(legacy,a);r['alt_random']=perturb
  elif name!='old':
   rich=name=='full';v1=cs.ranking(h1[name],m[name].read,rich);al=other(v1,a);alt[name]=al;second[name]=v1
   vec=cs.dphi(o0,a,obs1[a],al,ranked[name],v1,rich);feature[name]=vec;alloc[name]=float(vec@m[name].route.w);glob[name]=m[name].constant()
 r['alt']=alt;r['alloc']=alloc
 if phase in ('practice','trial'):
  plan={nm+'_'+br:[aa[nm],aa[nm] if br=='R' else al] for nm,al in alt.items() for br in 'RS'}
 else:
  a=aa['full'];al=alt['full'];o=aa['old'];e=aa['end'];rcoin=bool(rng.integers(2));r['coin']=rcoin
  plan=dict(old_once=[o,None],old_repeat=[o,o],new_empirical=[a,a],repeat=[a,a],switch=[a,al],coin=[a,a if rcoin else al],
     constant=[a,a if glob['full'] else al],adaptive=[a,a if alloc['full']>=0 else al],end_only=[e,e if alloc['end']>=0 else alt['end']])
  r['oldlock']=o if obs1[o][1]>0 else -1
 r['plan']=plan
 E.stage='issue_second';E.log('allocation',h,plan,r.get('oldlock'),alloc);E.stage='second_trials'
 obs2,step2,_=run(2,[b for a,b in plan.values() if b is not None]);r.update(step2=step2,o2=obs2);dec={};sco={}
 for name,(a,b) in plan.items():
  if phase=='practice':continue
  if name=='old_once':dec[name]=r['oldlock'];continue
  if name in ('old_repeat','new_empirical'):dec[name]=emp(a,obs1[a][1],b,obs2[b][1]);continue
  tag=(name.split('_')[0] if phase=='trial' else 'end' if name=='end_only' else 'full')
  h2=h1[tag]+[(b,obs2[b])];test=cs.ranking(h2,m[tag].read,tag=='full');dec[name]=keep(test,[a,b]);sco[name]={z:float(test[z]) for z in sorted({a,b})}
 E.stage='locked';E.log('lock',h,dec);r['keep']=dec;r['sco']=sco
 E.stage='independent_future';future=[]
 for t in range(3,11 if phase=='blind' else 7):
  yy,ids,bb=run(t,range(4));future.append(dict(y=yy,ids=ids,base=bb))
 r['future']=future;target=np.mean([[f['y'][j0][1] for j0 in range(4)] for f in future],axis=0)
 if phase=='practice':
  a=aa['explore'];b=alt['explore'];h=h1['explore'];views=[(h0,range(4)),(h,range(4)),(h+[(a,obs2[a])],[a]),(h+[(b,obs2[b])],[a,b])]
  return r,{tag:[cs.training_rows(H,target,idx,.25,tag=='full') for H,idx in views] for tag in m}
 if phase=='trial':
  learn={}
  for tag in m:
   y=lambda jj:float(target[jj]) if jj>=0 else 0.
   diff=y(dec[tag+'_R'])-y(dec[tag+'_S']);learn[tag]=(feature[tag],diff)
  r['credit']={tag:float(y) for tag,(v,y) in learn.items()};r['route_input']=feature
  return r,learn
 r['rank_before_first']=ranked;r['rank_after_first']=second
 return r,{}
def worker(arg):
 i,out,wire=arg;start=time.monotonic();md=out/'models'/str(i);md.mkdir();cfg=j(S4/'run1'/'start.json')['cfg']
 starts=(78140800000,79140800000,80140800000) if wire else (73140800000,74140800000,75140800000);cfg['starts'].update(**dict(zip(('practice','trial','blind'),starts)));cfg['seed']=408771 if wire else 408459
 W,lib,ip,early,late=sameC((cfg,out/'capture'),i,None);L={k:Learner(V5/'feedback_v405',i,k) for k in 'UT'};cards={};hs={}
 for k in 'UT':cards[k],ss=bank(i,k);hs.update(ss)
 put(md/'fixed_input.json',hs);minds={(k,tag):Mind() for k in 'UT' for tag in ('full','end')};tot={};secs={};natives={};ups={};ac=Counter()
 for phase in ('practice','trial','blind'):
  ps=time.monotonic();w=0;native=Counter();up=Counter();cnt=Counter();early_snap=False
  while True:
   rngs={k:np.random.default_rng(cfg['seed']+i*1329931+w*18691+(k=='T')*23+{'practice':0,'trial':82147111,'blind':174199051}[phase]) for k in 'UT'}
   study={k:issue(card,rngs[k]) for k,card in cards.items()}
   Z,_,d,counts,aux=W.panel(phase,w,84);up.update(counts);up.update(aux);put(d/'cards.json',{k:z[1] for k,z in study.items()});cc=Counter()
   with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fout:
    for k in 'UT':
     z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,b,phase,w,early[k],late[k],fout);rng=rngs[k];items=[];batch={'full':[],'end':[]}
     for hh in rng.permutation(np.flatnonzero(z['reach']))[:3 if wire else 15 if phase=='blind' else 10]:
      r,new=act(E,L[k],z,int(hh),rng,cards[k][0],study[k][0],minds,phase,k);items.append(r);cnt['ordinary']+=1;cnt['failed']+=r['failed'];cnt['eligible']+=new is not None
      if new is not None and phase!='blind':
       for tag in batch:
        if phase=='practice':batch[tag].extend(new[tag])
        else:batch[tag].append(new[tag])
     put(d/(k+'_cases.json'),items);cc.update(E.ct)
     for tag,rows in batch.items():
      if phase=='practice':minds[k,tag].read.update(rows)
      if phase=='trial':minds[k,tag].add_routes(rows)
   put(d/'usage.json',dict(native=cc,screen=counts,aux=aux));native.update(cc);w+=1;elapsed=time.monotonic()-ps
   if phase!='blind' and elapsed>= (600 if phase=='practice' else 300) and not early_snap:
    snap(md,'min10' if phase=='practice' else 'min20',minds,dict(phase=phase,waves=w,elapsed=elapsed,counts=cnt));early_snap=True
   if wire or (phase=='blind' and w>=12) or (phase!='blind' and (elapsed>=900 or w>=950)):break
  secs[phase]=time.monotonic()-ps;tot[phase]=dict(waves=w,**cnt);natives[phase]=native;ups[phase]=up
  if phase!='blind':snap(md,'value_frozen' if phase=='practice' else 'policy_frozen',minds,dict(phase=phase,waves=w,elapsed=secs[phase],counts=cnt))
 res=dict(i=i,counts=tot,seconds=secs,native=natives,screen=ups,wall=time.monotonic()-start);put(md/'exit.json',res);return res
def main():
 mode,name=sys.argv[1:3];assert mode in ('wire','formal');wire=mode=='wire';out=P/name;out.mkdir();(out/'capture').mkdir();(out/'models').mkdir()
 ids=[2] if wire else list(range(8));start=time.monotonic();files=[P/'PROTOCOL.md',Path(__file__),P/'decision408.py',V7/'train407.py',V7/'learner407.py'];put(out/'start.json',dict(mode=mode,sources=ids,sha={p.name:sha(p) for p in files},versions=(platform.python_version(),np.__version__)))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out,wire) for i in ids]))
 put(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,workers=rr));print([(x['i'],x['counts']) for x in rr])
if __name__=='__main__':main()

