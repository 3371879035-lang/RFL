from source422 import *
from read419 import extract_worker
if __name__=='__main__':
 o=P22/sys.argv[1];s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and all(sha(P22/f)==v for f,v in s['versions'].items()) and s['reader']==sha(V19/'read419.py')
 with ProcessPoolExecutor(len(s['ids'])) as ex:rr=list(ex.map(extract_worker,[(i,o,s['wire']) for i in s['ids']]))
 for a,b in zip(rr,e['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(o/'audit.json',dict(complete=True,workers=rr));print([(a['i'],a['counts']) for a in rr])
