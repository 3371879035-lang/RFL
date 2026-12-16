"""Read-only localisation in earlier paid practices; the unchosen third route never enters the V431 model."""
from pathlib import Path
import json,numpy as np,hashlib
P=Path(__file__).resolve().parent;P30=P.parent/'prospective_process_probe_v430'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 summary={};source_sha={}
 for a in 'DC':
  rows=[];excluded=[0,0];tot=[0,0]
  for i in range(8):
   f=(P if a=='D' else P30)/'practice'/f'{a}_{i}.npz';ff=P/'fit'/f'{a}{i}.npz';source_sha[f'{a}{i}']=[sha(f),sha(ff)]
   with np.load(f) as pack:ids,Z,M,gg=[pack[n] for n in ['ids','Z','M','goal']]
   with np.load(ff) as v:m,x=v['meta'],v['X']
   by={}
   for j,rt in enumerate(ids):by.setdefault(int(rt),[]).append(j)
   for (rt,st,t,s,observed,y0,y1),v in zip(m,x):
    q,d=map(int,v[2:4]);f0=np.flatnonzero(v[23:30]);col=8*int(v[22])+(int(f0[0]) if len(f0) else 7);ev=int(np.argmax(v[30:33]));u=q if not d else 1-q;can=[];tot[st]+=1
    for j in by[rt]:
     g=gg[j];z8=Z[j,t,u];z9=Z[j,(t+1)%8,q]
     if int(g==1)==v[1] and z8//16-2==v[16] and z9//16-2==v[17] and int(z8%16//4==g)==v[18] and int(z8%4==g)==v[19] and int(z9%16//4==g)==v[20] and int(z9%4==g)==v[21] and M[j,t,u,col]==ev:can.append(j)
    assert can
    if len(can)!=1:excluded[st]+=1;continue
    j=can[0];n=(t+2)%8;tar,alt=(int(Z[j,n,t0])//16-2 for t0 in [q,1-q]);m1,m2=(int(M[j,n,t0,col]) for t0 in [q,1-q]);assert tar==observed
    rows.append((rt,st,tar,alt,m1,m2))
  data=np.array(rows);summary[a]={}
  for st in (0,1):
   rows0=data[data[:,1]==st];ids,_,t,e,m,f=rows0.T
   summary[a][str(st)]=dict(entered=int(tot[st]),ambiguous_up_to_t9_excluded=int(excluded[st]),records=len(rows0),roots=len(np.unique(ids)),target_nonzero=int(sum(t!=0)),other_nonzero=int(sum(e!=0)),target_zero_other_nonzero=int(sum((t==0)&(e!=0))),target_nonzero_other_zero=int(sum((t!=0)&(e==0))),both_net_zero=int(sum((t==0)&(e==0))),both_net_zero_visible_same_question_on_both=int(sum((t==0)&(e==0)&(m<3)&(f<3))),both_net_zero_but_same_question_two_distinct_observations=int(sum((t==0)&(e==0)&(m<3)&(f<3)&(m!=f))),both_net_zero_question_diff_roots=len(np.unique(ids[(t==0)&(e==0)&(m<3)&(f<3)&(m!=f)])))
 with (P/'fit'/'archive_alternatives.json').open('x',encoding='utf8') as out:json.dump(dict(complete=True,groups=summary,inputs=source_sha,reader=sha(P/'historical_alternatives431.py'),note='Former paid alternate route, later diagnostics only; no new blind result or hypothesis/utility label used to match. Counts of rotated records are not independent.'),out,indent=2)
 print(summary)
if __name__=='__main__':main()
