"""Count terminal-blind changed commands and changed actual receipts separately; explanatory, cannot be selected before acting."""
from pathlib import Path
import gzip,json
from collections import Counter,defaultdict
E=Path(__file__).resolve().parent;r=E/'app1';load=lambda p:json.loads(p.read_text(encoding='utf8'))
def main():
 c=load(r/'start.json')['cfg'];parts=[];total=defaultdict(Counter)
 for s in c['sources']:
  for j in range(c['blind_panels']):
   d=r/str(s)/f'{j:03}_blind';P=load(d/'before_tasks.json');Z=load(d/'paired_feedback.json');O=load(d/'ordinary.json');rc={}
   with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
    for l in f:
     q=json.loads(l)
     if q[0]=='finished':rc[q[1]]=(tuple(q[-2][4:]),tuple(q[-1][4:]))
   for k,p in P.items():
    S=defaultdict(list);t={tuple(rc0):int(a) for a,rc0 in enumerate(p['candidate_cells'])}
    for idx,(h,ac) in enumerate(p['candidate_cells']):S[h].append(ac)
    rec=defaultdict(list)
    for h,xx in S.items():
     cmd=p['command'][str(h)];b0=O[k][h]['base']['id']
     for m in ('uniform','pooled','plugin','augmented'):
      chosen=cmd['cmd'][m]
      if chosen<0:continue
      ii=t[h,chosen];v=Z[k][str(ii)];n0=v['path']['id'];pr=cmd['pred'][m][xx.index(chosen)][0];ax=rc[n0];bx=rc[b0]
      for prefix,vv in [('submitted',ax[0]!=bx[0]),('executed',ax[1]!=bx[1])]:
       if vv:rec[prefix,m].append((pr,p['roots'][h],v['delta']))
    for a in ('uniform','pooled','plugin'):
     for pre in ('submitted','executed'):
      A=sorted(rec[pre,a],key=lambda v:(-v[0],v[1]));B=sorted(rec[pre,'augmented'],key=lambda v:(-v[0],v[1]));n=min(len(A),len(B));o=Counter(matched=n,all_A=len(A),all_B=len(B))
      for nm,x in [('A',A),('B',B)]:
       vals=[v[-1] for v in x[:n]];o[nm+'_gain']=sum(vals);o[nm+'_help']=sum(d>0 for d in vals);o[nm+'_harm']=sum(d<0 for d in vals)
      name=k+'/'+a+'_to_augmented/'+pre;total[name].update(o);parts.append(dict(source=s,panel=j,comparison=name,actual=o))
 with (E/'matched_action_receipts.json').open('x',encoding='utf8') as f:json.dump(dict(note='Exploratory equal numbers of differing submitted or executed t4/t5 command sequences vs frozen base for that root. Selection uses forecasts plus actual command receipts, never terminal scores. Not an online selector; source/panel/history matched separately, sources may differ in number.',total=total,panels=parts),f,indent=1)
if __name__=='__main__':main()

