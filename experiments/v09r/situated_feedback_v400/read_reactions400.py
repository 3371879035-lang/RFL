"""Within-root, same early action: distinguish announcing an intervention, submitting a different action, and actually receiving it."""
import json,gzip,argparse
from pathlib import Path
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def read(r):
 C=j(r/'start.json')['cfg'];assert j(r/'exit.json')['complete'];M=defaultdict(Counter);examples={}
 for i in C['sources']:
  for pa in range(C['blind_panels']):
   d=r/str(i)/f'{pa:03}_blind';raw={}
   with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
    for line in f:
     if not line.startswith(('["finish","U","whole_programs"', '["finish","T","whole_programs"')):continue
     z=json.loads(line);raw[z[1],z[3]]=z
   for k in 'UT':
    for row in j(d/(k+'_executed_whole.json'))['actual']:
     b=row['b'];rt=row['root'];gain=row['gain'];v={n:raw[k,info['id']] for n,info in row['arms'].items()}
     for n,m in [('live','open'),('shadow','mask'),('shadow','first_only')]:
      a,b0=v[n],v[m];assert a[6]==b0[6] and a[9][:5]==b0[9][:5] and a[10][:5]==b0[10][:5];tr,req=a[9:11];tr2,req2=b0[9:11];first=next((t for t,(x,y) in enumerate(zip(req,req2)) if x!=y),None);act=next((t for t,(x,y) in enumerate(zip(tr,tr2)) if x[2]!=y[2]),None);dv=gain[n]-gain[m];delivered=a[6]==tr[4][2];strata=['all','initial_received' if delivered else 'initial_not_received','new_first' if a[6]!=b else 'default_first']
      if first is not None:assert first>=5 and tr[:first]==tr2[:first] and tr[first][:2]==tr2[first][:2]
      if act is None:assert tr==tr2 and a[8]==b0[8] and dv==0
      else:assert first is not None and act>=first
      for st in strata:M[k+'/'+n+':'+m+'/'+st].update(n=1,intent=int(a[7][-1]!=b0[7][-1]),different_submitted=int(first is not None),different_executed=int(act is not None),different_terminal=int(a[8]!=b0[8]),net=dv,help=int(dv>0),harm=int(dv<0))
      key=k+'/'+n+':'+m+('/help' if dv>0 else '/harm')
      if dv and key not in examples:examples[key]=dict(source=i,panel=pa,root=rt,initial=[a[6],tr[4][2]],first_divergent_command=[first,req[first],req2[first]],first_divergent_execution=[act,tr[act][2],tr2[act][2]],same_public_when_deciding=[*tr[first][0],tr[first][1]],late=[a[7][-1],b0[7][-1]],outcomes=[a[8],b0[8]],net=dv)
 d=r/'reactions';d.mkdir()
 with (d/'result.json').open('x',encoding='utf8') as f:json.dump(dict(metrics=dict(M),examples=examples),f,ensure_ascii=False,separators=(',',':'))
 print([(k,v['n'],v['net']) for k,v in M.items() if k.endswith('/all')])
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);read(P/ap.parse_args().run)

