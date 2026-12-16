"""Was available ordinary history discarded? Preserve real public readings before t2 and bridge them by exact root/prefix."""
from ground393 import *
from program391 import enc,eye,FIELDS
from concurrent.futures import ProcessPoolExecutor
EARLY_FIELDS=tuple(f'{t}_{s}' for t in ('t0','t1') for s in FIELDS)+tuple('d01_'+s for s in FIELDS[:9])+tuple(f'{s}_{a}' for s in ('req0','did0','req1','did1') for a in range(4))
def past(ob,sub,xe):
 a,b=enc(ob[0]),enc(ob[1]);return np.r_[a,b,b[:9]-a[:9],eye(sub[0]),eye(xe[0]),eye(sub[1]),eye(xe[1])].astype(np.float32)
def collision(x,h,dy,eligible):
 # Count ordered opposing obligations at EXACTLY equal inputs for a given literal. Not a prediction accuracy or proof that unique rows generalize.
 o={};both={};m=Counter()
 for a in range(4):
  ix=np.flatnonzero(eligible[:,a]&(dy[:,a]!=0))
  for r in ix:
   ky=(a,x[r].tobytes());kg=(ky,h[r].tobytes());sg=int(dy[r,a]>0);o.setdefault(ky,[0,0])[sg]+=1;both.setdefault(kg,[0,0])[sg]+=1
 m.update(nonzero=sum(a+b for a,b in o.values()),exact_opposing=sum(a*b for a,b in o.values()),ambiguous_cells=sum(a*b>0 for a,b in o.values()),same_history_opposing=sum(a*b for a,b in both.values()),opposing_separated_by_history=sum(a*b for a,b in o.values())-sum(a*b for a,b in both.values()))
 return m
def source(i):
 src=P392/'run1';f=arr(H/'memory'/f'{i}.npz');v=js(H/'memory/index.json')['rows'][i];data={k:{} for k in K}
 for j in range(v['start'],v['stop']):
  p=src/str(i)/f'{j:03}_practice'
  if js(p/'result.json')['part']!='discover':continue
  z=arr(p/'before_scout.npz');F=js(p/'fact_tickets.json');pr={tuple(ky):(o,s,e) for ky,o,s,e in gziprows(p/'public_receipts.jsonl.gz')}
  for k in K:
   t=k+'_';forh={v['h']:v['root'] for a in ('ask','paired') for v in F[k+'/'+a]['paid'] if v['paired']}
   for h,id0 in forh.items():
    key=tuple(z[t+'ky'][h]);ab=z[t+'ab'][h];o,s,e=pr[key+(ab[0],)];o1,s1,e1=pr[key+(ab[1],)];assert s[:3]==s1[:3] and e[:3]==e1[:3] and o[:4]==o1[:4] and id0==key[0] and id0 not in data[k];data[k][id0]=past(o,s,e)
 out={};result={}
 for k in K:
  t=k+'_';X=f[t+'xx'];ids=f[t+'ids'];H0=np.stack([data[k][h] for h in ids]);assert set(ids)==set(data[k]);out.update({t+'ids':ids,t+'past':H0});dy=yscore(f[t+'B'][:,None,None],f[t+'bits'],f[t+'g'][:,None,None]);b=f[t+'base'];dy-=np.take_along_axis(dy,b[:,:,None],2);xx=X.reshape(2*len(ids),-1);dt=dy.reshape(-1,4);elig=~f[t+'menu'].reshape(-1,4);hp=np.repeat(H0,2,axis=0);now=[j for j,s in enumerate(BASIS) if s.startswith('t4_') or s.startswith('public_nom4_') or s.startswith('old_plan_requests_') or s=='goal_on_time'];result[k]={'all_inputs':collision(xx,hp,dt,elig),'physical_now':collision(xx[:,now],hp,dt,elig)}
 npz(H/'prefix_history'/f'{i}.npz',**out);return result
def main():
 d=H/'prefix_history';d.mkdir()
 with ProcessPoolExecutor(max_workers=6) as p:rr=list(p.map(source,range(8)))
 q={}; 
 for k in K:q[k]={m:dict(sum((Counter(v[k][m]) for v in rr),Counter())) for m in ('all_inputs','physical_now')}
 put(d/'summary.json',dict(total=q,by_source=rr,fields=EARLY_FIELDS))
if __name__=='__main__':main()
