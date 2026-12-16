"""Read the already-collected t8 original and both intervention traces, without using any t9/held outcomes to pick features or fit a rule."""
from results429 import P,read,save,sha
from collections import defaultdict,Counter
import itertools,json,gzip
def main():
 au=read(P/'blind1'/'audit.json');groups=defaultdict(list)
 for i in range(8):
  p=P/'blind1'/f'verified_{i}.json.gz';assert sha(p)==au['workers'][i]['sha']
  with gzip.open(p,'rt',encoding='utf8') as f:
   for r in json.load(f):
    if r['stratum']==1 and r['tie']:groups[i,r['w'],r['k']].append(r)
 tab=defaultdict(Counter);examples={};rows=[]
 for (i,w,k),rs in groups.items():
  fd=P/'blind1'/'capture'/str(i)/f'window_{w}_{k}';rec=read(fd/'records.json')['rows'];raw={}
  with gzip.open(fd/'chronology.jsonl.gz','rb') as fh:
   for line in fh:
    if b'"trial8_429"' not in line[:100]:continue
    ty,wave,a=json.loads(line)
    if a[1]=='trial8_429' and a[2] in ('episode','whole','edit'):raw[wave,a[3]]=a
  for r in rs:
   u=r['u'];wave=int(u.split(':')[0]);raw8=rec[u]['t8'];base=raw[wave,raw8[0]];T,C=[raw[wave,raw8[2][str(r[n])]] for n in ('target','contrast')]
   def trace(a):return a[9] if a[2]=='episode' else a[12] if a[2]=='edit' else a[10]
   def fires(a):return int(bool(a[10]) and a[8]!=a[9]) if a[2]=='edit' else sum(fr!=to for tt,fr,to in a[8])
   def end(a):return a[11] if a[2]=='edit' else a[9]
   assert all(a[:2]==[k,'trial8_429'] and a[4:7]==base[4:7] and (z%4,z%16//4)==(end(a),base[8]) for z,a in zip(r['observed8'],(T,C)))
   tb,tt,tc=map(trace,(base,T,C));ft,fc=fires(T),fires(C);assert (ft>0 or tb==tt) and (fc>0 or tb==tc)
   states=lambda a:[x[0] for x in a];tstate,cstate=states(tt),states(tc);m= r['observed8'][0]==r['observed8'][1];tag='same_terminal_and_score' if m else 'different_terminal_or_score';bt=next((k for k,(a,b) in enumerate(itertools.zip_longest(tstate,cstate)) if a!=b),None)
   flag=dict(cases=1,same_full_record=int(tt==tc),different_full_record=int(tt!=tc),different_recorded_observation_sequence=int(bt is not None),different_even_within_common_length=int(any(a!=b for a,b in zip(tstate,cstate))),neither_changed_action=int(not(ft or fc)),target_only_changed_action=int(ft>0 and not fc),alternative_only_changed_action=int(not ft and fc>0),both_changed_action=int(ft>0 and fc>0))
   for key in ('all',tag):tab[key].update(flag)
   if m and bt is not None and 'first_observation_divergence' not in examples:
    examples['first_observation_divergence']=dict(i=i,w=w,k=k,u=u,base8=base[8],two_endpoints=[end(T),end(C)],two_scores=[z//16-2 for z in r['observed8']],first_distinct_index_0_based=bt,recorded_obs_T=(None if bt>=len(tstate) else tstate[bt]),recorded_obs_C=(None if bt>=len(cstate) else cstate[bt]),n_steps=[len(tt),len(tc)],changes=[ft,fc])
   rows.append((i,w,k,u,m,bt))
 assert sum(v['cases'] for k,v in tab.items() if k!='all')==len(rows)==tab['all']['cases']
 save(P/'trace_gap.json',dict(post_hoc=True,records_source=sha(P/'blind1'/'audit.json'),cells=dict(tab),example=examples))
 with (P/'SIGNAL.md').open('a',encoding='utf8') as f:
  f.write('\n## 回到逐步实录，而不仅是看终点\n\n|第八次两种改法|案例|完整逐步记录不同|对齐到较短轨迹，仍有观测向量不同|两法都未实际改变动作|只有直接目标 / 只有另一法改变了动作|两法都改变了动作|\n|---|---:|---:|---:|---:|---:|---:|\n')
  for name,k in [('全部','all'),('终态和净分相同','same_terminal_and_score'),('终态或净分不同','different_terminal_or_score')]:
   z=tab[k];f.write(f"|{name}|{z['cases']}|{z['different_full_record']}|{z['different_even_within_common_length']}|{z['neither_changed_action']}|{z['target_only_changed_action']} / {z['alternative_only_changed_action']}|{z['both_changed_action']}|\n")
  f.write('\n这里只比较已经保存的每步记录，未把另一条路的中途读数传给模型。两条记录不同不等于某项差异造成了后续得失；它们只是下一轮可以事先预测、实际检验的候选信号。\n')
 print(dict(tab),examples)
if __name__=='__main__':main()
