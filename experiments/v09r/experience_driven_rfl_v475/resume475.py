from panels475 import *
def lock(name,files):
 put(name,dict(ns=time.time_ns(),files={str(p):sha(p) for p in sorted(set(files))}))
def verify(name):
 for f,h in read(name)['files'].items():assert sha(f)==h,f
def mix(job):
 k,x=job
 return k,dict(mechanism=prepare,memory=memory,streams=lambda r:stream(r,read("cal.json")),mg=grade_mech,tg=grade_memory,sg=grade_stream)[k](x)
def batched(groups):
 from itertools import zip_longest
 jobs=[item for row in zip_longest(*[[(k,z) for z in a] for k,a in groups.items()]) for item in row if item]
 out={k:[] for k in groups}
 for k,z in pool(mix,jobs):out[k].append(z)
 return out
def main():
 assert not (D/'seal.json').exists()
 verify('stage0_lock.json')
 assert read('manifest.json')=={k:list(roots(k)) for k in splits}
 lock('restart_lock.json',['resume475.py','wire.json','stage0_lock.json'])
 data=batched({k:roots(k) for k in ('mechanism','memory','streams')})
 z=data['mechanism'];mat=matching(z);other={i:j for a,b in mat for i,j in [(a,b),(b,a)]}
 data['mechanism']=pool(submit,[(v,z[other[i]] if i in other else None) for i,v in enumerate(z)])
 names=[]
 for k,x in data.items():names.append(k+'.json');put(names[-1],x)
 lock('seal.json',['wire.json','stage0_lock.json','restart_lock.json']+names);verify('seal.json');verify('stage0_lock.json')
 print('all sealed',flush=True);lock('open_dev.json',['seal.json'])
 grade=batched(dict(mg=data['mechanism'],tg=data['memory'],sg=data['streams']))
 for k,z in grade.items():put(k+'.json',z)
 lock('finish.json',['open_dev.json','mg.json','tg.json','sg.json']);print('development scored',flush=True)
if __name__=='__main__':main()
