from loop469 import *
def primitive_check(c,t,p):
 # Separate native replay from public observations, no call to roll()/macro controller.
 w=make(c,t);obs=w.observe();hist=[obs.hero];h=0;st=False;used=False;latch=None;origin=None;vs=[]
 while not w.done:
  b,tags,(reach,scr,d,jump,h0)=N.grid_state(obs,h,obs.hero,st,w.t)
  a=b if not tags[0] else N.grid_edit(p[0],(reach,scr,d,jump,h),b)
  if latch is not None and (reach[latch]==0 or tags[2] and site_dist(obs.hero,origin)>=4):latch=None
  if p[3]>=0 and not used and tags[2] and site_dist(obs.hero,p[1:3])<=2 and reach[p[3]%8]>=3:latch=p[3]%8;origin=obs.hero;used=True
  if latch is not None:a=latch+8*int(p[3]>=8 and jump and d<=10 and reach[latch]>=4)
  obs,_=w.step(a);st=obs.hero==hist[-1];hist.append(obs.hero);h=(a+2)%8 if st else a%8;vs.append(a)
 return hist,vs
def wire(r,net):
 c=context(r);b=base(c);v=roll(c,0,b,detail=True);assert primitive_check(c,0,b)==(v['path'],v['actions'])
 test=None
 for t in range(8):
  v=roll(c,t,b);opts=routes(v)
  for rr in opts:
   p=(b[0],*rr);z=roll(c,t,p,detail=True)
   if z['routehit']>=0 and z['heldsteps']>=2:
    assert primitive_check(c,t,p)==(z['path'],z['actions']);test=(p,z['heldsteps']);break
  if test:break
 assert test;st=begin(c,net,'rfl',mem0());_,a=finish(c,net,'rfl',mem0(),st,0,'sealed');s2=copy.copy(st);s2['pairs']=st['pairs'][::-1];_,b2=finish(c,net,'rfl',mem0(),s2,0,'sealed')
 assert a==b2 and expose(st,0,'sealed') is None
 assert all(finish(c,net,'rfl',mem0(),st,0,k)[1]['key']==a['key'] for k in ('true','shuffle'))
 return dict(root=r,base_equiv=True,macro=test,key=a['key'],sealed_null=True,total=sum(i for i,y in a['log']))
def worker(arg):
 global model
 r,tag=arg
 if 'model' not in globals():model=load(tag+'_rfl.pt')
 c=context(r);x,_=fold(c,model,None);rows=[]
 for k,ars in enumerate(x['rows']):
  pair=x['pairs'][k];p=tuple(x['pre']['p'])
  if not pair or not repair(*pair):rows.append([]);continue
  opts=[(p[0],*s) for s in routes(x['v'])];legacy=[(p[0],-2,0,a) for a in range(4)]
  trials=[]
  for j in range(4):
   cache={};t=4000+4*k+j;trials.append([dict(q=q,quad=quad(c,t,p,q,cache)) for q in opts+legacy])
  rows.append(trials)
 return dict(root=r,x=x,rows=rows)
def stats(z):
 count=dict(roots=len(z),eligible_roots=0,eligible=0,fixed=0,per_tape=0,legacy_fixed=0,true=0,sealed=0,shuffle=0,stable=0)
 for row in z:
  anyhit=False
  for k,trial in enumerate(row['rows']):
   if not trial:continue
   count['eligible']+=1;anyhit=True;tab={}
   for t,lst in enumerate(trial):
    anyq=False
    for entry in lst:
     q=tuple(entry['q']);hit=int(kind(entry['quad'])!=0);tab[q]=tab.get(q,0)+hit
     if q[1]>=0:anyq|=bool(hit)
    count['per_tape']+=anyq
   val=max([n for q,n in tab.items() if q[1]>=0],default=0);count['fixed']+=val;count['stable']+=val>=2;count['legacy_fixed']+=max([n for q,n in tab.items() if q[1]==-2],default=0)
   for mode in ('true','sealed','shuffle'):count[mode]+=tab.get(tuple(row['x']['rows'][k][mode]['q']),0)
  count['eligible_roots']+=anyhit
 den=count['eligible']*4;count['den']=den;count['passed']=bool(count['eligible_roots']>=8 and count['fixed']>=.075*den and count['true']>count['sealed'] and count['true']>0);return count
if __name__=='__main__':
 import sys
 i=int(sys.argv[1]);tag=sys.argv[2]
 wf='wire.json' if i==0 else f'wire{i}.json'
 if not (D/wf).exists():put(wf,[wire(r,load(tag+'_rfl.pt')) for r in roots('wire')])
 with ProcessPoolExecutor(max_workers=6) as ex:z=list(ex.map(worker,[(r,tag) for r in list(roots('dev'))[48*i:48*(i+1)]],chunksize=1))
 put(f'dev{i}.json',z);s=stats(z);put(f'gate{i}.json',s);print(s)

