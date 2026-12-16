from pathlib import Path
import sys,os
V=Path(__file__).resolve().parent;PRE=V.parent/'earned_revisit_v441';sys.path.insert(0,str(PRE))
import field441 as f
from field441 import Board,e,np,Library,Expert,single,mode,PAIRS,SOURCE,COMMON,LIMIT,VAL,B,fullq,sg,queryname,issue,clear,source_law,hh
from world441 import rd,wr,dig,enc,hashlib,json,time,gzip,Counter,ProcessPoolExecutor,P0
SEED442=44209317
STARTS={'practice':1767442000000,'blind':1873442000000};WINDOWS={'practice':24,'blind':8}
METHODS=['learned','ordinary','legacy','whole_again','mean_only','shuffle']
def cases(i,ph,o,ct):
 cfg=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];cfg['seed']=SEED442;cfg['starts'].update(STARTS);S,lib,ip,early,late=e.old.ev.sameC((cfg,o/'world'),i,None)
 ag={k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:e.old.ev.oldmodel(i,k) for k in 'UT'}
 for w in range(WINDOWS[ph]):
  panel=S.panel(ph,w,84)[0]
  for k in 'UT':
   z=panel[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];args=(S,cfg,k,z,ref,ph,w,early[k],late[k],e.Null());orig=e.Quiet(*args);tw=[Board(p,*args) for p in P0];rng=np.random.default_rng(SEED442+i*96293+w*491+int(k=='T')*1223+int(ph=='blind')*2473)
   for h in rng.permutation(np.flatnonzero(z['reach']))[:20]:
    h=int(h);r,p=e.old.ordinary(orig,ag[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(r['failed'])
    if p is None:continue
    bo,ep=p;a,*others=[tuple(map(int,v)) for v in r['opts']];b=next((v for v in others if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted((a,b));j=e.Case(orig,r,ep,rules);ties=[];cy=[]
    for t in (0,1):
     ff,rr=j.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],ff['bit']]);cy.append(j.confirm(t,3))
    ct['two_legal']+=1
    if np.all(e.nn(np.asarray(cy))==0):
     ct['enrolled']+=1;src=dict(i=i,k=k,w=w,h=h,root=int(r['rt']),g=r['g'],r=rules,ties=ties,original=e.reduced(bo),x=e.packx(bo,rules,r['g'],ties).tolist())
     yield src,[e.Case(z0,r,ep,rules) for z0 in tw]
    for z0 in (orig,*tw):clear(z0)
def signed_features(x,h,inc,cp,cz,res,o):
 gains=np.stack([ex.m[4:]@VAL for ex in h.e])
 nom0=res[-1]['nom'][0];F=[]
 for q in range(4):
  m=np.asarray(res[q]['m']);n=np.asarray(res[q]['nom']);pair=h.both(q)[:,:6];rc=res[q];vo=res[o]['value'];dist=np.bincount(n,weights=m,minlength=4);nomp=float(m[n!=nom0].sum())
  z=np.r_[np.eye(4)[inc],np.eye(4)[q],np.eye(4)[nom0],cp/B,cz%5-2,np.eye(6)[cz//5],h.rho, h.e[0].m[COMMON]@VAL,h.e[1].m[COMMON]@VAL,
          gains.flatten(),pair.flatten(),m,dist,nomp,np.abs(pair[0]-pair[1]).sum()/2,rc['cost']/B,res[o]['cost']/B,rc['value'],vo,rc['value']-vo,x];F.append(z)
 return np.asarray(F,'f4')
def ranking(res,qs):return min(qs,key=lambda q:(-res[q]['value'],res[q]['cost'],q))
def make_plan(h,x,inc,c,z):
 res=h.scores(inc,c,[-1,*range(10)]);o=ranking(res,[-1,*range(4,10)]);w=ranking(res,range(4,10));allq=ranking(res,[-1,*range(10)]);idx=0 if allq==o else 1+allq
 assert idx in range(5)
 return [o,0,1,2,3,w],idx,signed_features(x,h,inc,c,z,res,o),[res[q]['value']-res[o]['value'] for q in range(4)],res
def collect(job):
 i,ph=job;L=Library();cfg=rd(PRE/'fit'/'lock.json');rho=cfg['rho'];o=V/ph;ct=Counter();training=ph=='practice';outrows=[];model=None
 if not training:
  from infer442 import RouteSelector
  model=RouteSelector()
 path=o/f'raw_{i}.jsonl.gz'
 with gzip.open(path,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(tag,val):fp.write(enc([tag,val])+'\n')
  for s,tw in cases(i,ph,o,ct):
   root=s['root'];side=source_law(root);task=L.task(s['x']);base=task[3];fresh=Expert(task,cfg['k']);old=fresh;ch=0;note('case',s)
   for t0 in range(7):
    nom=single(old).nominate(0,0,False) if t0==6 else None;q=fullq(0,nom) if t0==6 else SOURCE[t0];t=2+t0;note('source_issue',[t,q]);z,c,raw=issue(tw[side],t,q,s['g'],L,base);note('source_read',[z,c,raw]);ct['source_steps']+=c;ch+=c;old=old.updated(q,z)
   inc=nom if single(old).gain(0,nom)>0 else 0;note('carry',[inc,ch]);row=dict(rt=root,inc=inc,ch=ch)
   blocks=[]
   for b in (0,1):
    j=tw[side^b];stream=[];note('branch',b)
    for t in (12,22):
     cache={}
     def buy(tm,q):
      if (tm,q) not in cache:
       note('issue',[tm,q]);z,c,raw=issue(j,tm,q,s['g'],L,base);note('read',[z,c,raw]);cache[tm,q]=(z,c);ct['unique_target_ticket_steps']+=c;ct['unique_target_tickets']+=1
      return cache[tm,q]
     z,cp=buy(t,COMMON);h=mode(old,fresh,rho,'active').read(COMMON,z);qs,leg,X,fore,res=make_plan(h,s['x'],inc,cp,z)
     scores=None;parts=None;sel=None
     if model is not None:
      scores,parts=model.predict(X);sel=[int(np.argmax(np.r_[0,scores[key]])) if key in scores else {'ordinary':0,'legacy':leg,'whole_again':5}[key] for key in METHODS]
     note('plan',dict(t=t,cz=z,cp=cp,rho=h.rho,queries=qs,legacy=leg,forecast=fore,signed_nom=[res[q]['nom'] for q in range(4)],p=[res[q]['m'] for q in range(4)],xhash=hashlib.sha256(X.tobytes()).hexdigest(),selection=sel,score=scores))
     actions=[];costs=[];noms=[];masked=[];codes=[];routed={};extrain=2 if training else 1
     for jidx,a in enumerate(qs):
      note('route_issue',[jidx,a]);xx=None;ec=0;h1=h
      if a>=0:xx,ec=buy(t+1,a);h1=h.read(a,xx)
      v=h1.nominate(inc,cp+ec);p=h1.gain(inc,v);qf=fullq(inc,v);note('nominate',[jidx,v,qf,p,h1.rho]);ac=[];co=[]
      for rep in range(extrain):
       yy,cf=buy(t+2+rep,qf);poster=h1.read(qf,yy);u=poster.gain(inc,v);final=v if u>0 else inc;cost=cp+ec+cf
       assert cost<=126;note('retained',[jidx,rep,yy,cf,u,final,cost]);ac.append(final);co.append(cost);ct['logical_route_steps']+=cost
      actions.append(ac);costs.append(co);noms.append(v);masked.append(v if p>0 else inc);codes.append(-1 if xx is None else xx)
     rec=dict(X=X,legacy=leg,analytic=fore,q=qs,ac=actions,cost=costs,nom=noms,mask=masked,z=codes,first=[cp,z,h.rho])
     if not training:rec.update(sel=sel,model_scores=[scores[k] for k in ('learned','mean_only','shuffle')],pieces=parts)
     stream.append(rec)
    blocks.append(stream)
   # All live decisions on both physical branches are frozen first; only a separate future process supplies realized target feedback.
   Ys=[]
   for b in (0,1):
    j=tw[side^b];ys=[];start,n=(64,32) if training else (128,48)
    for t in range(start,start+n):
     rf,cr=j.obs(t,range(4));ys.append([f.effect(cr[v]['bit'],rf['bit'],s['g']) for v in range(4)]);note('future',[b,t,j.raw(t)]);ct['future_physical_steps']+=rf['steps']+sum(len(cr[v]['sub']) for v in range(4))
    Ys.append(ys)
   for k in blocks[0][0]:row[k]=np.array([[z[k] for z in stream] for stream in blocks])
   row['y']=np.array(Ys,'i1');outrows.append(row);note('end',root)
   if len(outrows)%100==0:fp.flush();print(f'{ph} shard{i} cases {len(outrows)}',flush=True)
 assert outrows;dst=o/f'data_{i}.npz';assert not dst.exists();np.savez_compressed(dst,**{k:np.stack([r[k] for r in outrows]) for k in outrows[0]});res=dict(i=i,n=len(outrows),counts=ct,sha=dig(dst),raw=dig(path));wr(o/f'exit_{i}.json',res);return res
def run(ph):
 o=V/ph;o.mkdir();(o/'world').mkdir()
 meta=dict(utc=time.time(),seed=SEED442,phase=ph,starts=STARTS,windows=WINDOWS,protocol=dig(V/'PROTOCOL.md'),model=dig(V/'MODEL.md'),collector=dig(Path(__file__)),base_fit=dig(PRE/'fit'/'lock.json'),base_learner=dig(PRE/'learner441.py'),base_plant=dig(PRE/'world441.py'),base_field=dig(PRE/'field441.py'))
 if ph=='blind':meta.update(fit=dig(V/'fit'/'lock.json'),selector=dig(V/'infer442.py'))
 wr(o/'start.json',meta)
 with ProcessPoolExecutor(8) as pp:rs=list(pp.map(collect,[(i,ph) for i in range(8)]))
 wr(o/'done.json',dict(utc=time.time(),cases=sum(x['n'] for x in rs),shards=rs));print(enc([r['n'] for r in rs]),flush=True)
if __name__=='__main__':run(sys.argv[1])

