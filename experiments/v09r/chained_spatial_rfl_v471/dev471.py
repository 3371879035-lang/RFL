from voi471 import *
def wire(r,net):
 c=context(r);b=base(c);z=roll(c,0,b,detail=True,receipt=True);w=make(c,0);o=w.observe();head=0;prev=o.hero;stuck=False
 for j,(a,raw) in enumerate(zip(z['actions'],z['spatial'])):
  req,tags,params=N.grid_state(o,head,prev,stuck,w.t);act=N.grid_edit(b[0],params,req) if tags[0] else req;assert a==act and list(o.hero)==list(raw[:2])
  prev=o.hero;o,_=w.step(a);stuck=prev==o.hero;head=(a+2)%8 if stuck else a%8
  assert list(o.hero)==list(raw[2:4]);assert list(map(bool,[raw[9],raw[12]]))==o.monster_visible.tolist()
  for k in (0,1):
   if o.monster_visible[k]:assert list(raw[7+3*k:9+3*k])==list(o.monster_positions[k]-o.hero)
 assert w.done
 # Verify the encoded origin, basis, endpoint, and independent spatial/summary masking.
 for t in range(10):
  orig=roll(c,t,b,receipt=True)
  if menu(orig):break
 site=menu(orig)[0];q=(b[0],*site['xy'],site['ex'][0]);v=short(orig);ans=[orig,orig]
 f=feat(v,ans,mem0(),b,q,b);su=feat(v,ans,mem0(),b,q,b,'summary');assert (f[:80]==su[:80]).all() and not su[80:].any()
 ax=dirs[np.argmax(site['feat'][8:16])];ax=ax/np.linalg.norm(ax);rel=np.array(orig['path'][-1])-site['xy'];expect=[rel@ax/24,rel@np.array([-ax[1],ax[0]])/24];assert np.allclose(f[82:84],expect) and f[80]==1
 st=begin(c,net,'rfl',mem0());pairs=[pay(st['meter'],c,k,b,tuple(st['pre']['p']),'assay',True) for k in (11,12)];hashes=[];sealed=[]
 for mode in MODES:
  a=expose(pairs,0,mode);m,h,choice,_=follow(c,net,'rfl',st,a,'summary' if mode=='summary' else 'full',st['meter'].left);hashes.append(N.ar.dig([st['v'],st['pre']]))
  if mode=='sealed':
   assert a is None;_,_,q2,_=follow(c,net,'rfl',st,expose(pairs[::-1],0,mode),'full',st['meter'].left);assert choice==q2
 assert len(set(hashes))==1
 return dict(root=r,native_frames=len(z['actions']),key=hashes[0],spatial_aligned=True,sealed_null=True)
def worker(arg):
 global net
 r,tag=arg
 if 'net' not in globals():net=load(tag+'_rfl.pt')
 f=controlled(context(r),net,None);return dict(root=r,f=f,chains=chains(r,f,4000))
def evaluate_dev(data):
 c=Counter()
 for x in data:
  good=chit=False
  for i,pr in enumerate(x['f']['pairs']):
   if not repair(*pr):continue
   good=True;c['eligible']+=1
   for mode,ls in x['chains'][i].items():
    v=[kind(z) for z in ls];c[mode]+=sum(k>0 for k in v);c[mode+'_synergy']+=v.count(1);c[mode+'_prevent']+=v.count(2)
    if mode=='full':chit|=any(v)
  c['eligible_roots']+=good;c['full_hit_roots']+=chit
 c['mechanism_go']=bool(c['eligible_roots']>=8 and c['full_hit_roots']>=2 and c['full']>max(c['summary'],c['sealed']));return dict(c)
if __name__=='__main__':
 import sys
 i=int(sys.argv[1]);tag=sys.argv[2];put(f'wire{i}.json',[wire(r,load(tag+'_rfl.pt')) for r in roots('wire')])
 with ProcessPoolExecutor(max_workers=6) as ex:data=list(ex.map(worker,[(r,tag) for r in list(roots('dev'))[64*i:64*(i+1)]],chunksize=1))
 put(f'dev{i}.json',data);g=evaluate_dev(data);put(f'devstat{i}.json',g);print(g)

