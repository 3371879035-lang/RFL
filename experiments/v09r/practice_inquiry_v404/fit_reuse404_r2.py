from pathlib import Path
import json,sys,pickle,numpy as np
from reuse404 import Transfer,Head,design
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def rec(p,ph):
 assert j(p/'exit.json')['complete']
 for i in j(p/'start.json')['sources']:
  for d in sorted((p/str(i)).glob('*_'+ph)):
   with np.load(d/'public_before.npz') as x:
    for track in 'UT':
     for r in j(d/(track+'_cases.json')):yield i,track,x[track+'_x'][r['h']],r
def main():
 ph=sys.argv[1];inp=P/sys.argv[2];out=P/sys.argv[3];out.mkdir()
 if ph=='practice':
  BP=[];SS=[];RR=[];count=0
  for i,track,x,r in rec(inp,ph):
   ids,B,S,R=design(x,r['g'],i,track,r['menu'],[dict(v,e=np.asarray(v['e'])) for v in r['edits']]);Y=np.mean([y['Y'] for y in r['outcomes']],0);BP.append((B[ids],Y[ids]));count+=1
   if len(S):
    ds=Y[7:]-Y[[z['p'] for z in r['edits']]];SS.append((S,ds));RR.append((R,ds))
  model=Transfer(Head(BP,404042),Head(SS,404043),Head(RR,404044))
  with (out/'model.pkl').open('xb') as f:pickle.dump(model,f,protocol=5)
  info=dict(fit_roots=count,edit_roots=len(SS),proposed_edits=sum(len(x) for x,y in SS),fit_steps=[model.b.steps,model.s.steps,model.r.steps]);(out/'fit.json').write_text(json.dumps(info),encoding='utf8');print(info)
 else:
  outd={}
  for i,k,x,r in rec(inp,ph):
   y=r['outcomes'][0]['Y'];p=r['picks'];o=outd.setdefault(f'{i}:{k}',{m:dict(n=0,delta=0,wins=0,losses=0) for m in ('rich','struct')})
   for m in o:
    diff=y[p[m]]-y[p['base']];v=o[m];v['n']+=1;v['delta']+=diff;v['wins']+=int(diff>0);v['losses']+=int(diff<0)
  for s in outd.values():
   for v in s.values():v['admit']=v['delta']>0
  (out/'decision.json').write_text(json.dumps(outd),encoding='utf8');print(outd)
if __name__=='__main__':main()
