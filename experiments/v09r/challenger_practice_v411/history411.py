from infra411 import *
def worker(args):
 i,out,wire=args;models={k:source(i,k) for k in 'UT'};stats=Stats();counts=Counter()
 for previous in (V10/'blind1',V10/'action_credit'/'test1'):
  assert read(previous/'exit.json')['complete']
  dirs=sorted((previous/'capture'/str(i)).glob('*_blind'))
  for dp in (dirs[:1] if wire else dirs):
   trs=traces(dp)
   for k in 'UT':
    for r in read(dp/(k+'_cases.json')):
     if 'q' not in r:continue
     ct=Context(trs[k,r['h']],r['g'],r['opts'],*models[k]);q=ct.q;assert q==r['q']['self'];o=r['obs']['y'][str(q)];s,c=ct.first(o);assert s==r['nom']['self'] and c==r['nom']['cross']
     y=r['one']['y'][str(s)];A=array_y(r['future']);h=Question(ct,o,y);z=credit(h,A);stats.teach(h,z,.5);counts.update(failures=1,original_third_can_matter=int(np.ptp(z)>1.e-12))
     for i0,i1 in ((0,1),(4,5)):
      o=A[i0,q];s,c=ct.first(o);h=Question(ct,o,A[i1,s]);z=credit(h,np.delete(A,[i0,i1],axis=0));stats.teach(h,z,.25)
 st=out/'models'/str(i);st.mkdir();stats.save(st/'stats.npz');return dict(i=i,counts=counts,views=stats.n,weight=stats.weight)
def main():
 mode,name=sys.argv[1:3];ids=modes(mode);out=prep(name);st=time.monotonic();dump(out/'start.json',dict(mode=mode,sources=ids,sha={n:sha(P/n) for n in ('PROTOCOL.md','MODEL.md','decision411.py','history411.py','infra411.py')},origins=[sha(V10/'blind1'/'audited.json'),sha(V10/'action_credit'/'test1'/'result.json')]))
 with ProcessPoolExecutor(len(ids)) as pool:rows=list(pool.map(worker,[(i,out,mode=='wire') for i in ids]))
 total=Stats()
 for i in ids:total.add(Stats.load(out/'models'/str(i)/'stats.npz'))
 total.save(out/'base.npz');dump(out/'exit.json',dict(complete=True,workers=rows,seconds=time.monotonic()-st,base=sha(out/'base.npz')));print('history',total.weight,total.n)
if __name__=='__main__':main()

