from source423 import *
from read419 import extract_worker
from trace422 import extract
if __name__=='__main__':
 o=P23/'practice1';e=read(o/'exit.json');s=read(o/'start.json');assert e['complete'] and all(sha(P23/f)==a for f,a in s['versions'].items())
 with ProcessPoolExecutor(8) as ex:rr=list(ex.map(extract_worker,[(i,o,False) for i in s['ids']]))
 for a,b in zip(rr,e['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(o/'audit.json',dict(complete=True,workers=rr));de=P23/'trace_new';de.mkdir()
 with ProcessPoolExecutor(8) as ex:rs=list(ex.map(extract,[(i,o,de) for i in s['ids']]))
 dump(de/'done.json',dict(complete=True,source=sha(o/'audit.json'),workers=rs));print([(x['i'],x['roots']) for x in rs])
