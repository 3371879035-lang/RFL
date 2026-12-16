from study403 import *
from native402 import Session,pub
from process403 import Path as Reader,SENSORS
from component403 import find_steps,fx,val,evidence,MODES as CMODES
from concurrent.futures import ProcessPoolExecutor
def xrun(E,h,tape,ep,slot,u,old,new):
 plan=ep.menu[slot];ky=('edit',h,tape,pid(plan),u,old,new)
 if ky in E.cache:return E.cache[ky]
 stream=ep.enact(slot);req=stream.early;actual=(new if u==4 and req==old else req);assert E.start(h)['legal'][actual];s=Session(E.world(E.start(h),tape),E.z,h,int(actual));matched=bool(u==4 and actual!=req)
 while s.e.live:
  tt=len(s.sub);o=list(s.ob());q=stream.next(tt,o,s.sub,s.did,s.o4[:9])
  if tt==u and q==old:q=new;matched=True
  s.send(tt,int(q),o)
 end=s.e.finish();tr=pub(end);E.sid+=1;v=dict(sid=E.sid,bit=int(end.result),tr=tr,sub=list(s.sub));E.log('edit',E.sid,h,tape,pid(plan),u,old,new,matched,v['bit'],tr,s.sub);E.ct.update(episodes=1,steps=len(tr),conditional_edits=1);E.cache[ky]=v;return v
def all4(E,h,tape,ep,jj,u,aa,bb,tt,dim,ids=(0,1,2,3)):
 rf=E.ref(h,tape);g=E.start(h)['g'];z=[]
 for p in ids:
  if p<=1:v=E.play(h,tape,ep.menu[jj if p else 0])
  elif p==2:v=xrun(E,h,tape,ep,0,u,aa,bb)
  else:v=xrun(E,h,tape,ep,jj,u,bb,aa)
  z.append(v)
 return dict(ref=rf['sid'],ids=[v['sid'] for v in z],Y=[totalu(rf['bit'],v['bit'],g) for v in z],S=[val(v,tt,dim) for v in z])
def worker(args):
 i,c,out,mr,sp,ph,wire,skill=args;W,lib,ip,early,late=sameC((c,out),i,None);home=mr/str(i)
 with (home/('last.pkl' if wire else 'min10.pkl')).open('rb') as f:sn=pickle.load(f)
 ag={k:Agent.load(A/'feedback_v402'/str(i)/k) for k in 'UT'};tot=Counter();up=Counter()
 for w in range(1 if wire else sp[ph+'_panels']):
  Z,_,d,up1,up2=W.panel(ph,w,sp['pool']);uu=Counter(up1);uu.update(up2);up.update(uu);ct=Counter()
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fout:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,b,ph,w,early[k],late[k],fout);sv=sn[k];idx=sv['store'];rng=np.random.default_rng(sp['seed']+w*17311+i*91099+int(k=='T')+101*timephase(ph));outrows=[];model=None
    if ph=='blind':
     with (skill/f'{i}.pkl').open('rb') as f:model=pickle.load(f)
    for h0 in rng.permutation(np.flatnonzero(z['reach']))[:(8 if wire else sp['tasks'])]:
     h=int(h0);a=E.start(h);ep,_,mm,slot=origin(E,h,ag[k],sv['default'][0]);m=ep.menu;E.stage='ordinary';E.log('start',h,slot,codes(m));og=E.play(h,-1,m[0]);ins=ep.after(og);basic=dict(h=h,rt=a['rt'],g=a['g'],sid=og['sid'],bit=og['bit'],menu=codes(m));E.log('observed',h,og['sid'],og['bit'],a['g'],ins is not None)
     if ins is None:outrows.append(basic);continue
     loc=idx.lookup(feature(ep,og,ins),signatures(m));reader=Reader(loc,ins.B,sv['cal'],sv['beta']);jj,cc,prior_sign,pre=reader.issue(uniform=(int(rng.choice(ins.B.ii)),int(rng.integers(M))));tt=5+cc//5;dim=int(SENSORS[cc%5]);E.stage='initial_hypothesis';E.log('issued',h,jj,cc,prior_sign,pre);E.stage='actual_first';ys,rf=E.slate(h,0,m,[0,jj]);l=E.play(h,0,m[0]);r=E.play(h,0,m[jj]);dy=ys[jj][0]-ys[0][0];seen=int(events(r,l)[cc]);reader.read(jj,cc,dy,seen);post=reader.forecast(jj,cc);sg=int(1 if post[1]>post[3] else 3);ts=find_steps(l,r,tt);E.log('fact',h,rf,l['sid'],r['sid'],dy,seen,sg,ts);z0=dict(**basic,j=jj,c=cc,tt=tt,dim=dim,prior_sign=prior_sign,sg=sg,pre=pre,post=post,dy=dy,seen=seen,first=[rf,l['sid'],r['sid']],ts=ts)
     if not ts:outrows.append(z0);continue
     rows=[]
     for u in ts:
      aa,bb=int(l['sub'][u]),int(r['sub'][u]);xs,xf=fx(l,r,tt,dim,sg,u,ts,a['g'],dy,pre,post);rows.append(dict(u=u,a=aa,b=bb,xs=xs,xf=xf,tests=[]))
     get=lambda z,t,quals=(0,1,2,3):all4(E,h,t,ep,jj,z['u'],z['a'],z['b'],tt,dim,quals)
     if ph=='practice':
      E.stage='tuition';E.log('issued_all',h,ts)
      for row in rows:row['tests']=[get(row,t) for t in (1,2,3,4)]
      outrows.append(dict(**z0,alts=rows));continue
     draw=int(rng.integers(len(rows)));which,scores=model.issue(rows,draw);E.stage='issue_edit';E.log('edit_questions',h,which,draw,scores);E.stage='component_trial'
     for ri in sorted(set(which.values())):rows[ri]['tests'].append(get(rows[ri],1))
     nom={};rough={}
     for n,ix in which.items():nom[n],rough[n]=model.nominate(n,rows[ix],sg)
     E.stage='nominate_whole';E.log('nominate',h,which,nom,rough);E.stage='confirm_whole';receipts={};keep={};after={}
     for n,ix in which.items():
      p=nom[n];rs=get(rows[ix],2,(0,p));keep[n],after[n]=model.keep(n,rough[n],rs['Y'][1]-rs['Y'][0],p);receipts[n]=rs
     E.log('keep',h,receipts,keep,after);E.stage='held'
     for ix in sorted(set(which.values())):rows[ix]['future']=[get(rows[ix],t) for t in range(3,7)]
     # Compare the executed policy against every old menu member for genuine path novelty; post-lock only.
     seenold=[E.paths(h,t,m)[1] for t in range(3,7)];E.stage='audit_offline_uniform'
     for row in rows:
      if 'future' not in row:row['future']=[get(row,t) for t in range(3,7)]
     outrows.append(dict(**z0,alts=rows,q=which,draw=draw,scores=scores,nom=nom,prior_value=rough,con=receipts,kept=keep,value=after,oldids=seenold))
    put(d/(k+'_records.json'),outrows);ct.update(E.ct)
  put(d/'usage.json',dict(native=ct,up=uu));tot.update(ct)
 return dict(native=tot,up=up)
def timephase(ph):return int(ph=='blind')
def main():
 out=P/sys.argv[1];out.mkdir();mr=P/sys.argv[2];ph=sys.argv[3];wire='--wire' in sys.argv;sp=j(P/'component_contract.json');c=j(mr/'start.json')['cfg'];c['starts'].update(sp['wire_starts' if wire else 'starts']);skill=P/(sys.argv[4] if ph=='blind' else '.');S=c['sources'];files=['component_contract.json','component403.py','native_component403.py'];t=time.monotonic()
 if ph=='blind':assert (skill/'fit.json').exists();files.append('fit_component403.py')
 put(out/'start.json',dict(cfg=c,sp=sp,source_snapshot=('last.pkl' if wire else 'min10.pkl'),phase=ph,hashes={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in files}));res=[]
 with ProcessPoolExecutor(min(4,len(S))) as ex:res=list(ex.map(worker,[(i,c,out,mr,sp,ph,wire,skill) for i in S]))
 put(out/'exit.json',dict(complete=True,cost=res,wall=time.monotonic()-t));print(res,flush=True)
if __name__=='__main__':main()

