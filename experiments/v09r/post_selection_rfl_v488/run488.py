from chain488 import *
def lock(name,files):
 put(name,dict(ns=time.time_ns(),files={str(p):sha(p) for p in sorted(set(files))}))
def verify(name):
 for f,h in read(name)['files'].items():assert sha(f)==h,f
def mix(job):
 k,x=job
 if k in ('sg','tg'):x=json.loads(x)
 y=dict(mechanism=prepare,memory=memory,streams=all_stream,netval=fork,mg=grade_mech,tg=grade_memory,sg=grade_stream,cg=grade_chain)[k](x)
 return k,(N.ar.js(y) if k in ('streams','memory') else y)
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
 files=[p.name for p in D.iterdir() if p.suffix in ('.py','.npz','.json','.md','.cpp','.dll','.sha','.txt')]
 for m in list(sys.modules.values()):
  f=getattr(m,'__file__',None)
  if f:
   p=Path(f).resolve()
   if D.parents[2] in p.parents and D not in p.parents and p.suffix=='.py' and p.is_file():files.append(os.path.relpath(p,D))
 files+=[os.path.relpath(p,D) for p in (N.D/'maps').iterdir()]
 lock('stage0_lock.json',files);verify('stage0_lock.json')
 put('wire.json',list(workers.map(wire,roots('wire'))))
 print('8 wired',flush=True)
 trace=[];accepted=[]
 for k in range(0,4096,128):
  for u in workers.map(admit,list(roots('challenge'))[k:k+128]):
   trace.append({j:w for j,w in u.items() if j not in ('all','kept')})
   if u['ok'] and len(accepted)<256:accepted.append(u)
  print('chain',len(trace),len(accepted),flush=True)
  if len(accepted)==256:break
 put('admission.json',trace);put('challenge.json',accepted)
 data=batched({k:roots(k) for k in ('mechanism','memory','streams')})
 z=data['mechanism'];mat=matching(z);other={i:j for a,b in mat for i,j in [(a,b),(b,a)]}
 data['mechanism']=list(workers.map(submit,[(v,z[other[i]] if i in other else None) for i,v in enumerate(z)]))
 names=['admission.json','challenge.json']
 for k,x in data.items():
  names.append(k+'.json')
  if k=='mechanism':put(names[-1],x);continue
  # Workers compact each record exactly once. Stream an array of objects, not strings.
  with (D/names[-1]).open('x',encoding='utf8') as f:
   f.write('[')
   for i,entry in enumerate(x):
    assert entry.startswith('{') and entry.endswith('}') and isinstance(json.loads(entry),dict)
    f.write((',' if i else '')+entry)
   f.write(']')
 lock('seal.json',['wire.json','stage0_lock.json']+names);verify('seal.json');verify('stage0_lock.json')
 print('all sealed',flush=True);lock('open_dev.json',['seal.json'])
 grade=batched(dict(cg=accepted,netval=roots("netval"),mg=data['mechanism'],tg=data['memory'],sg=data['streams']))
 for k,z in grade.items():put(k+'.json',z)
 lock('finish.json',['open_dev.json','mg.json','tg.json','sg.json','netval.json','cg.json']);print('development scored',flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(11) as workers:main()
