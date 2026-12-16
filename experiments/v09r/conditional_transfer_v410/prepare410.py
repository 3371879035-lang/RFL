from infra410 import *
from reader410 import sym
from learner407 import design
from itertools import combinations
def target(uu):
 # Three mutually exclusive disturbances: two practice, one later return. All 4! orders equally weighted.
 n=len(uu);total=uu.sum(0);y=np.zeros(6)
 for i,j in combinations(range(n),2):
  y+=((uu[i]+uu[j])>0)*(total-uu[i]-uu[j])
 return y/(n*(n-1)/2*(n-2))
def worker(args):
 i,src,out,kind,wire=args;md=out/'models'/str(i);md.mkdir();ns=Counter();hashes={};start=time.monotonic();prev={k:previous(i,k)[0] for k in 'UT'}
 group={k:[] for k in 'UT'};ph='trial' if kind=='archive' else 'practice'
 dirs=sorted((src/'capture'/str(i)).glob('*_'+ph))
 if kind=='archive' and wire:dirs=dirs[:3]
 for iw,dp in enumerate(dirs):
  tr=traces(dp);hs={}
  for k in 'UT':
   cf=dp/(k+'_cases.json');hs[k]=sha(cf);bank=prev[k];rows=group[k]
   for r in read(cf):
    ns['ordinary']+=1
    if 'opts' not in r:continue
    opts=r['opts'];first=tr[k,r['h']];x=design(first,r['g'],opts);sc=bank.from_public(first,r['g'],opts);delta=sc.joint/sc.marg[:,:,None]-sc.prior
    oc=np.full((5,6),-1,dtype=np.int8);dv=np.zeros((5,6,6));yy=np.zeros((5,6))
    if kind=='archive':
     assert sc.digest()==r['promise']['digest'];tapes=array_y([r['probe']]+r['future']);assert tapes.shape==(5,6,3);utils=tapes[:,:,1]
     for j in range(5):
      oc[j]=[sym(h) for h in tapes[j]];dv[j]=delta[np.arange(6),oc[j]];yy[j]=target(np.delete(utils,j,axis=0))
    else:
     q=r['q'];o=sym(r['obs']['y'][str(q)]);oc[0,q]=o;dv[0,q]=delta[q,o];yy[0]=target(array_y(r['tapes'])[:,:,1])
    rows.append((r['rt'],iw,x,sc.marg,sc.prior,oc,dv,yy));ns['eligible']+=1
  hashes[dp.name]=hs
 for k,z in group.items():
  with (md/(k+'.npz')).open('xb') as f:np.savez_compressed(f,**dict(zip(('ids','wave','x','m','p','oc','dh','y'),map(np.stack,zip(*z)))))
 dump(md/'inputs.json',hashes);return dict(i=i,n=ns,seconds=time.monotonic()-start)
def main():
 mode,kind,name=sys.argv[1:4];wire=mode=='wire';ids=modes(mode);assert kind in ('archive','new');src=OLD/'BC1' if kind=='archive' else HERE/('practice_wire1' if wire else 'practice1');assert read(src/'exit.json')['complete'];out=begin_out(name);start=time.monotonic()
 dump(out/'start.json',dict(mode=mode,kind=kind,sources=ids,source=str(src),source_exit=sha(src/'exit.json'),code=sha(Path(__file__))))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,src,out,kind,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,workers=rr,wall=time.monotonic()-start));print([(e['i'],e['n']) for e in rr],flush=True)
if __name__=='__main__':main()

