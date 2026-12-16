from common413 import *
def roots(out):
 got=set();n=0
 for p in (out/'capture').glob('*/*_blind/*_cases.json'):
  i,k=int(p.parents[1].name),p.name[0]
  for r in read(p):got.add((i,k,r['rt']));n+=1
 return got,n
if __name__=='__main__':
 b=P/'opportunity_cost_b'/'blind1';assert read(b/'audit.json')['complete'] and read(P/'blind1'/'audit.json')['complete']
 a,na=roots(P/'blind1');c,nc=roots(b);inter=a&c;assert not inter
 dump(b/'separate_roots.json',dict(first_ordinary_records=na,second_ordinary_records=nc,first_unique_source_track_rt=len(a),second_unique_source_track_rt=len(c),overlap_by_source_track_rt=len(inter),overlap_in_rt_identifiers=len({r for i,k,r in a}&{r for i,k,r in c})));print(na,nc,len(inter))

