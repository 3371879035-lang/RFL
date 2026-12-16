from engine import *
import pickle
def pack(f,v):
 with open(f,'xb') as h:pickle.dump(v,h,protocol=5)
def unpack(f):
 with open(f,'rb') as h:return pickle.load(h)
def traincase(task):
 r,name=task
 return run(r,name,'train')
def build(k):
 a,b=[(0,256),(256,640),(640,1024)][k]
 ids=list(roots('fit'))[a:b]
 tasks=[(r,('r' if r%2 else 's')+str(k-1) if k else None) for r in ids]
 t=time.time()
 with ProcessPoolExecutor(12) as ex:
  rows=[]
  for row in ex.map(traincase,tasks):
   rows.append(row)
   if len(rows)%64==0:print('streams',len(rows),'visits',sum(len(z['pts']) for z in rows),round(time.time()-t),flush=True)
 pack(f'fit{k}.pkl',rows)
if __name__=='__main__':build(int(sys.argv[1]))
