"""What information was discarded by the comparison target? Uses recorded observations only."""
from pathlib import Path
from collections import defaultdict,Counter
import gzip,json
E=Path(__file__).resolve().parent
def J(p):return json.loads(p.read_text(encoding='utf8'))
def go():
 r=E/'duel1';cfg=J(r/'start.json')['cfg'];q=defaultdict(Counter);who={};xtra={}
 for i in cfg['sources']:
  d0=r/str(i)
  for ph,j in [('practice',n) for n in range(cfg['train_panels'])]+[('blind',n) for n in range(cfg['blind_panels'])]:
   d=d0/f'{j:03}_{ph}';cards=J(d/'choices_before_ordinary.json');ops=J(d/'actual_comparisons.json');blocks=J(d/'paid_before_comparison.json');tr={}
   if ph=='practice':
    with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
     for line in f:
      z=json.loads(line)
      if z[0]=='finished' and z[5].startswith('actual/'):
       _,sid,k,h,root,tag,slot,bit,path,submitted,executed=z;pub=[v[0]+[v[1]] for v in path];tr[sid]=(bit,submitted[4:],executed[4:],pub[5:],path)
   for k in ('U','T'):
    lits={(h,a):(dy,ep) for h,a,dy,ep in ops[k]}
    if ph=='practice':
     for block in blocks[k]:
      h,a,b=(block[v] for v in ('same','a','b'));v1,e1=lits[h,a];v2,e2=lits[h,b];bit1,sub1,ex1,p1,t1=tr[e1['id']];bit2,sub2,ex2,p2,t2=tr[e2['id']];tie=v1==v2;pchange=p1!=p2;bitdiff=bit1!=bit2;q[k].update(train_duels=1,scalar_tie=int(tie),tied_bits_differ=int(tie and bitdiff),tied_post_observations_differ=int(tie and pchange),tied_executed_diff=int(tie and ex1!=ex2),tied_submitted_diff=int(tie and sub1!=sub2),tied_any_fact_diff=int(tie and (bitdiff or pchange or ex1!=ex2)),tied_bit_identical_path_diff=int(tie and not bitdiff and pchange))
      if tie and pchange and k not in who:who[k]=dict(source=i,wave=j,root=cards[k][str(h)]['root'],recipes=[a,b],after_t4_executed=[ex1,ex2],first_next_obs=[p1[:1],p2[:1]],terminal_bits=[bit1,bit2],relative_utility=[v1,v2])
    else:
     for h,light in cards[k].items():
      h=int(h);c=light['set']
      if len(c)!=2:continue
      tru=[lits[h,a][0] for a in c];b=max(tru);different=tru[0]!=tru[1];p=light['forecast'];rank=light['rank'];old=int(lits[h,rank['prior']][0]==b)
      if not different:continue
      for m in ('paired','distributed'):
       new=int(lits[h,rank[m]][0]==b);oldmargin=p['prior'][0]-p['prior'][1];newmargin=p[m][0]-p[m][1];st=q[k+'/'+m];st.update(dist=1,preserved_correct=int(old and new),undid_correct=int(old and not new),repaired=int(not old and new),both_wrong=int(not old and not new));st['old_abs_margin']+=abs(oldmargin);st['new_abs_margin']+=abs(newmargin)
 with (E/'duel_factual_information.json').open('x',encoding='utf8') as f:json.dump(dict(counts=q,examples=who,definition='post observations = actual public states plus nominal at t5 until the last action on each complete path. Physically different does not mean difference is useful for the goal.'),f,indent=1,ensure_ascii=False)
if __name__=='__main__':go()

