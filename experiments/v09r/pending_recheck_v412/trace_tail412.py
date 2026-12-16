"""Post-blind diagnosis: did a local change disappear from the matched, public state channels by the last observation?"""
from collections import Counter
from pathlib import Path
from statistics import median
import json,gzip,sys
P=Path(__file__).resolve().parent
def main():
 o=P/sys.argv[1];counts=Counter();dur=[];tail=[];eg={};rd=lambda p:json.loads(p.read_bytes())
 for d in sorted((o/'capture').glob('*/*_blind')):
  raw={}
  with gzip.open(d/'native.jsonl.gz','rb') as f:
   for line in f:
    if b',"return_old",' not in line:continue
    a=json.loads(line)
    if a[2] in ('edit','episode'):raw[a[0],a[3]]=a
  for k in 'UT':
   rows=rd(d/(k+'_cases.json'));cases={r['rt']:r for r in rows}
   for c in rows:
    if c.get('kind')!='payer' or c['plan']['return_to']['full'] is None:continue
    rt,j=c['plan']['return_to']['full'];r=cases[rt];t=c['returns'][str(rt)];obs=t['y'][str(j)];counts['paid']+=1
    if obs[0]!=3 or obs[1]!=0:continue
    counts['local_state_change_but_zero']+=1;time=r['opts'][j][0];bb=raw[k,t['ids'][0]];ee=raw[k,t['ids'][2][str(j)]];U=bb[9];E=ee[12];delta=[j0 for j0 in range(time+1,max(len(U),len(E))) if j0>=len(U) or j0>=len(E) or U[j0][0][1:9]!=E[j0][0][1:9]];assert delta and delta[0]<=time+3
    dur.append(len(delta));same=len(U)==len(E);ll=(len(U)-1-delta[-1]) if same else 0;suffix=ll>0;tail.append(ll);tag='different_length' if not same else 'rejoined_by_last' if suffix else 'still_different_at_last'
    counts[tag]+=1;counts['equal_suffix_two_or_more']+=int(ll>=2);counts['terminal_bits_changed']+=int(bb[8]!=ee[11]);counts['goal_bit_changed']+=int(obs[2]!=0)
    if tag not in eg:eg[tag]=dict(i=d.parent.name,track=k,rt=rt,edit=r['opts'][j],length=[len(U),len(E)],differing_ticks=delta,identical_tail=ll,utility=obs[1],goal=obs[2])
 assert counts['paid']==rd(o/'process_signals.json')['groups']['full_all']['n'] and counts['local_state_change_but_zero']==rd(o/'process_signals.json')['groups']['full_all']['local_change_zero_final']
 with (o/'trace_tail.json').open('x',encoding='utf8') as f:json.dump(dict(counts=counts,median_different_observed_ticks=median(dur) if dur else None,median_matching_public_suffix=median(tail) if tail else None,examples=eg,scope='Descriptive only; comparing eight public channels before actions at matched ticks. Matching is not equality of hidden dynamics or proof of cause. Terminal bit masks are audit only.'),f,indent=2)
 print(counts)
if __name__=='__main__':main()
