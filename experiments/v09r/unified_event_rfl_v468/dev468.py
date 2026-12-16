from loop468 import *
def wire(env,r):
 c=scen(env,r,0,0);z=make(c,0);want=roll(c,0,trace=True);ref=[];marks=[-1,-1]
 if not env:o=z.observe();prev=o.hero;h=0;stuck=False
 while (z.live if env else not z.done):
  if env:
   f,_=z.inspect();a=f.base;z.step();ref.append([list(f.x),a,a,list(z.trace[-1].at.x)]);flags=[not z.intact,not z.timely]
  else:
   a,tags,par=grid_state(o,h,prev,stuck,z.t);prev=o.hero;o,ff=z.step(a);stuck=o.hero==prev;h=(a+2)%8 if stuck else a%8;ref.append([[*prev,a],a,a,list(o.hero)]);flags=[stuck,bool(par[0][h]<3 and tags[1] and par[2]<=5)]
  for j,b in enumerate(flags):
   if b and marks[j]<0:marks[j]=len(ref)-1
 end=([int(z.intact),int(bool(z.finish().result&1)),int(z.finish().result==3)] if env else [int(m<0) for m in marks]+[int(ff.completed)])
 assert ref==want['log'] and end==want['y']
 net=loadnet(f'warm_{env}_rfl.pt');st=begin(c,net,'rfl',mem0());mm,z=finish(c,net,'rfl',mem0(),st,0,'sealed');st2=copy.copy(st);st2['pairs']=list(reversed(st['pairs']));_,alt=finish(c,net,'rfl',mem0(),st2,0,'sealed')
 assert z==alt and expose(st['pairs'],0,'sealed') is None and sum(x[0] for x in z['log'])==budget(env)
 for mode in ('shuffle','true'):
  _,q=finish(c,net,'rfl',mem0(),st,0,mode);assert q['prekey']==z['prekey']
 return dict(root=r,native_frames=len(ref),trace_sha=ar.dig(ref),prekey=z['prekey'],sealed_null=True,cost=budget(env))
def work(arg):
 r,env,tag=arg
 global MODEL
 if 'MODEL' not in globals():MODEL=loadnet(f'{tag}_{env}_rfl.pt')
 c=scen(env,r,0,0);x,_=fold(c,MODEL);gg=fork_grade(c,x,4000)
 return dict(root=r,fold=x,grades=gg)
def overview(env,rows):
 ct=dict(roots=len(rows),local_roots=0,local_trials=0,changed=0,primary_trials=0,true=0,sealed=0,shuffle=0);kinds={a:{z:0 for z in ('none','synergy','prevention')} for a in ('true','sealed','shuffle')}
 for x in rows:
  f=x['fold'];p=P(f['pre']['pg']);real=False
  for k,(ars,gr) in enumerate(zip(f['rows'],x['grades'])):
   pair=f['pairs'][k];tar=repair(*pair) if pair and all(f['pairs']) else [];good=bool(tar if env else 0 in tar)
   ct['changed']+=ars['true']['q']!=ars['shuffle']['q'];ct['local_trials']+=int(bool(tar));ct['primary_trials']+=good;real|=good
   if good:
    for a in ars:
     for zz in gr[a]:
      v=chain_kind(env,p,P(ars[a]['q']),zz);ct[a]+=int(v!='none');kinds[a][v]+=1
  ct['local_roots']+=real
 ct['kinds']=kinds;ct['pass']=bool(ct['local_roots']>=4 and ct['true']>ct['sealed']) if not env else bool(ct['local_roots']>=1 and ct['changed']>0)
 return ct
if __name__=='__main__':
 import sys
 tag=sys.argv[1];i=int(sys.argv[2])
 for env in (0,1):
  if i==0:write(f'wiring{env}.json',[wire(env,r) for r in roots('wire',env)])
  rs=list(roots('dev',env))[48*i:48*(i+1)]
  with ProcessPoolExecutor(max_workers=6) as ex:z=list(ex.map(work,[(r,env,tag) for r in rs],chunksize=1))
  write(f'dev{i}_{env}.json',z);c=overview(env,z);write(f'gate{i}_{env}.json',c);print(env,c,flush=True)

