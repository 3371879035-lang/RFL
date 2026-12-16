from panels478 import *
def lock(name,files):
 put(name,dict(ns=time.time_ns(),files={str(p):sha(p) for p in sorted(set(files))}))
def verify(name):
 for f,h in read(name)['files'].items():assert sha(f)==h,f
def mix(job):
 k,x=job
 return k,dict(mechanism=prepare,memory=memory,streams=all_stream,netval=fork,mg=grade_mech,tg=grade_memory,sg=grade_stream)[k](x)
def batched(groups):
 from itertools import zip_longest
 jobs=[item for row in zip_longest(*[[(k,z) for z in a] for k,a in groups.items()]) for item in row if item]
 out={k:[] for k in groups}
 for k,z in workers.map(mix,jobs):
  out[k].append(z)
  if len(out[k])%100==0:print(k,len(out[k]),time.ctime(),flush=True)
 return out
def main():
 assert not (D/'seal.json').exists()
 put('manifest.json',{k:list(roots(k)) for k in splits})
 files=[p.name for p in D.iterdir() if p.suffix in ('.py','.npz','.json','.md','.cpp','.dll')]
 for m in list(sys.modules.values()):
  f=getattr(m,'__file__',None)
  if f:
   p=Path(f).resolve()
   if D.parents[2] in p.parents and D not in p.parents and p.suffix=='.py' and p.is_file():files.append(os.path.relpath(p,D))
 files+=[os.path.relpath(p,D) for p in (N.D/'maps').iterdir()]
 lock('stage0_lock.json',files);verify('stage0_lock.json')
 put('wire.json',list(workers.map(wire,roots('wire'))))
 print('8 wired',flush=True)
 data=batched({k:roots(k) for k in ('mechanism','memory','streams')})
 z=data['mechanism'];mat=matching(z);other={i:j for a,b in mat for i,j in [(a,b),(b,a)]}
 data['mechanism']=list(workers.map(submit,[(v,z[other[i]] if i in other else None) for i,v in enumerate(z)]))
 names=[]
 for k,x in data.items():names.append(k+'.json');put(names[-1],x)
 lock('seal.json',['wire.json','stage0_lock.json']+names);verify('seal.json');verify('stage0_lock.json')
 print('all sealed',flush=True);lock('open_dev.json',['seal.json'])
 grade=batched(dict(netval=roots("netval"),mg=data['mechanism'],tg=data['memory'],sg=data['streams']))
 for k,z in grade.items():put(k+'.json',z)
 lock('finish.json',['open_dev.json','mg.json','tg.json','sg.json','netval.json']);print('development scored',flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(14) as workers:main()
