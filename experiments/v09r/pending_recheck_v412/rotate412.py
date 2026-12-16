"""Two full chronological counterfactual readings of the actually observed eight-branch bank. No simulator."""
from infra412 import *
from memory412 import *
from collections import defaultdict
def readraw(dp):
 raw={}
 with gzip.open(dp/'native.jsonl.gz','rb') as f:
  for line in f:
   if b',"ordinary","episode",' not in line and b',"independent_visits",' not in line:continue
   a=json.loads(line)
   if a[2] in ('episode','edit'):raw[a[0],a[3]]=a[9 if a[2]=='episode' else 12]
 return raw
def calc(view,items,W,A,raw,k,rr):
 outs=[];D={};past=[];prev=None;R=ALL+('archive_only',);final={};cnt=Counter()
 def yy(r,t,j):return r['future'][4*view+t]['y'][str(j)]
 def fp(r,t,j):
  bb=r['future'][4*view+t];return fingerprint(raw[k,bb['ids'][0]],raw[k,bb['ids'][2][str(j)]],r['opts'][j],yy(r,t,j))
 for t,(r,ct) in enumerate(items):
  rt=r['rt'];slot=t%6
  if slot==0:past=[];D={};prev=None
  q=ct.q;o=yy(r,0,q);s,_=ct.first(o);v=yy(r,1,s);h=Question(ct,o,v);sc=h.score(A['head'],'full');b0=h.pick(sc);p=pack_public(ct,sc,b0,o,v);last={n:b0 for n in R}
  if slot==4:
   ls=links(past,p);perm=list(map(int,rr.permutation(len(ls))));idx,pl=choose(p,ls,W,perm);ixold,pold=choose(p,ls,A['arch'],perm);idx['archive_only']=ixold['full']
   for n,j in idx.items():last[n]=ls[j]['j'] if j>=0 else b0
   my={j:fp(r,2,j) for j in set(last.values())};prev=ls,idx,pl,my,ixold,pold
  if slot==5:
   ls,idx,pl,my,ixold,pold=prev;use,_,_=funding(p,ls,idx,pl,my,W)
   # Archived dose here only uses its own full branch, not other hypothetical roles.
   j=ixold['full'];use['archive_only']=False
   if j>=0:
    l=ls[j];u=pold[j]['old']+after_features(l,my[l['j']])@A['arch']['post'];use['archive_only']=bool(u[0]>local(p,b0)@A['arch']['local'][:,0])
   for n,k0 in use.items():
    if not k0:continue
    last[n]=-1;li=ls[idx[n]]['mem'];donor=D[li['seq']];j0=li['j'];assert final[li['seq']][n]==-1
    final[li['seq']][n]=j0 if yy(donor,3,j0)[1]>0 else -1;cnt[n]+=1
  final[rt]={n:keep3(p,j,yy(r,2,j)) if j>=0 else keep2(p) for n,j in last.items()}
  if slot<4:
   D[rt]=r;past.extend(pending(p,b0,final[rt]['v411'],rt,[(q,o,fp(r,0,q)),(s,v,fp(r,1,s)),(b0,yy(r,2,b0),fp(r,2,b0))]))
 for t,(r,ct) in enumerate(items):
  visits=r['future'][4*(1-view):4*(1-view)+4];v=np.mean([[z['y'][str(j)][1] for j in range(6)] for z in visits],0);g=np.mean([[z['y'][str(j)][2] for j in range(6)] for z in visits],0);base=np.mean([z['base'][0] for z in visits]);y=final[r['rt']]
  outs.append(({n:float(v[j]) if j>=0 else 0. for n,j in y.items()},{n:float(base+(g[j] if j>=0 else 0.)) for n,j in y.items()}))
 return outs,cnt
def worker(args):
 i,out,wire=args;md,head=front(i);meta=read(out/'start.json');hist=P/('wire_archive1' if wire else 'archive1')
 with np.load(P/meta['train']/'freeze.npz',allow_pickle=False) as z:W={n:z[n] for n in z.files}
 with np.load(hist/'freeze.npz',allow_pickle=False) as z:arch={n:z[n] for n in z.files}
 M=defaultdict(Counter);pair=defaultdict(Counter);C=Counter();total=0
 for w,dp in enumerate(sorted((out/'capture'/str(i)).glob('*_blind'))):
  raw=readraw(dp)
  for k in 'UT':
   items=[(r,Context(raw[k,r['first'][0]],r['g'],r['opts'],*md[k])) for r in read(dp/(k+'_cases.json')) if 'q' in r];D=[]
   for view in range(2):
    rng=np.random.default_rng(41249047+i*809771+w*65713+(k=='T')*6763+view*580007+int(wire)*23917)
    vals,num=calc(view,items,W,{'head':head,'arch':arch},raw,k,rng);D.append(vals)
    for n,x in num.items():C[n]+=x/2
   for j in range(len(items)):
    total+=1;ks=D[0][j][0];u={n:(D[0][j][0][n]+D[1][j][0][n])/2 for n in ks};stage=items[j][0]['kind']
    for n,du in u.items():
     m=M[n];m.update(n=1,u=du,goal=(D[0][j][1][n]+D[1][j][1][n])/2);m['delta_'+stage]+=du-u['v411'];d=u['full']-du;pair[n].update(d=d,w=int(d>0),l=int(d<0),t=int(d==0))
 assert total==next(a['n']['eligible'] for a in read(out/'exit.json')['workers'] if a['i']==i)
 return dict(i=i,n=total,arms=M,paired=pair,return_per_view=C)
def main():
 mode,name=sys.argv[1:3];out=P/name;assert read(out/'exit.json')['complete'] and read(out/'start.json')['mode']==mode;ids=modes(mode)
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out,mode=='wire') for i in ids]))
 dump(out/'rotated.json',dict(protocol=sha(P/'SUPPLEMENT.md'),views=2,new_simulations=0,sources=rr));print([(r['i'],r['n']) for r in rr])
if __name__=='__main__':main()
