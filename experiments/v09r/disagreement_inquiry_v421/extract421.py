from source421 import *
from read419 import extract_worker
if __name__=='__main__':
 o=P/sys.argv[1];s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and all(sha(P/f)==v for f,v in s['versions'].items()) and sha(V19/'read419.py')==s['depends']
 with ProcessPoolExecutor(len(s['ids'])) as ex:a=list(ex.map(extract_worker,[(i,o,s['wire']) for i in s['ids']]))
 for i,j in zip(a,e['workers']):assert i['counts']==j['counts'] and i['physical']==j['physical']
 dump(o/'audit.json',dict(complete=True,workers=a));print([(v['i'],v['counts']) for v in a])
