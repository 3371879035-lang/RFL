"""After the blind table: inventory, not a replacement acceptance policy or additional trial."""
from pathlib import Path
import json
from collections import Counter
P=Path(__file__).resolve().parent
def main():
 out=P/'blind1';read=lambda f:json.loads(f.read_bytes());summary=read(out/'summary.json');rows=Counter();base_zero_candidates=Counter();base_per_root=Counter()
 for source in sorted((out/'capture').iterdir()):
  for dp in sorted(source.glob('*_blind')):
   for k in 'UT':
    for r in read(dp/(k+'_cases.json')):
     if 'q' not in r:continue
     q=r['q']['full'];s=r['s']['full'];b=r['b']['full'];keep=r['keep']['full'];obs=[(q,r['first_test']['y'][str(q)][1]),(s,r['second_test']['y'][str(s)][1]),(b,r['third']['y'][str(b)][1])]
     u={j:sum(t['y'][str(j)][1] for t in r['future']) for j in {s,b}};actual={j:[v for a,v in obs if a==j] for j in {s,b}};pos=[j for j in u if u[j]>0]
     zeros=[j for j in u if not any(actual[j])];sg=lambda u:'good' if u>0 else 'harm' if u<0 else 'flat'
     if keep<0 and zeros:
      base_per_root.update(with_zero=1,any_positive=int(any(u[j]>0 for j in zeros)),any_harm=int(any(u[j]<0 for j in zeros)))
      for j in zeros:base_zero_candidates[sg(u[j])]+=1
     if not pos or keep!=-1:continue
     rows.update(found_positive_but_chose_base=1,all_positive_edits_received_only_zero=int(all(j in zeros for j in pos)),at_least_one_positive_edit_received_only_zero=int(any(j in zeros for j in pos)),no_positive_edit_received_only_zero=int(all(j not in zeros for j in pos)))
 assert rows['found_positive_but_chose_base']==summary['blind']['details']['groups']['opportunity']['found_chose_base']
 data=dict(lost=rows,unretained_only_zero_edits_when_base_chosen=base_zero_candidates,base_roots=base_per_root,scope='Descriptive after blind; zero means observed utility deltas only, not indistinguishable public trajectories. Signs use eight already-run external visits. A candidate is counted once per root; two candidates can belong to one root.')
 with (out/'unretained.json').open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=2)
 print(data)
if __name__=='__main__':main()
