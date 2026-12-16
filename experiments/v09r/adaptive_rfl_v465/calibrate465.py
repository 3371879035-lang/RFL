from engine465 import *
from concurrent.futures import ProcessPoolExecutor
def collect(split,sl):
 with ProcessPoolExecutor(4) as p:
  return [x for row in p.map(calroot,[(split,r,sl) for r in roots(split)],chunksize=4) for x in row]
if __name__=='__main__':
 data=collect('voi_fit',[1,1]);put('voi_model.json',dict(slopes=slfit(data),rows=data))

