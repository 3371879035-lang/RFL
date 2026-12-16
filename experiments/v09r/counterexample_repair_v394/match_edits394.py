"""Post-result explanatory readout. Equal numbers of proposed edits, no tuning, frozen forecasts and all-actual programme outcomes."""
import json
from pathlib import Path
from collections import Counter,defaultdict
E=Path(__file__).resolve().parent;r=E/'app1';read=lambda p:json.loads(p.read_text(encoding='utf8'))
def run():
 assert (r/'readout3/summary.json').exists()
 methods=[('pooled','augmented'),('uniform','augmented'),('plugin','augmented')];out=defaultdict(Counter);parts=[];ex={}
 for i in read(r/'start.json')['cfg']['sources']:
  for j in range(read(r/'start.json')['cfg']['blind_panels']):
   d=r/str(i)/f'{j:03}_blind';z=read(d/'before_tasks.json');fs=read(d/'paired_feedback.json');old=read(d/'ordinary.json')
   for k,P in z.items():
    ix=defaultdict(list);pay=defaultdict(dict);acted=defaultdict(dict)
    for n,(h,op) in enumerate(P['candidate_cells']):
     v=fs[k][str(n)];ix[h].append(op);pay[h][op]=v['delta'];b=old[k][h]['base'];q=v['path'];acted[h][op]=int((b['req4'],b['req5'])!=(q['req4'],q['req5']))
    rec={}
    for m in ('pooled','uniform','plugin','augmented'):
     rr=[];top={}
     for h,opts in ix.items():
      t=P['command'][str(h)];v=t['pred'][m];it=max(range(len(v)),key=lambda w:v[w][0]);op=opts[it];s=v[it][0];assert t['cmd'][m]==(op if s>0 else -1);top[h]=op
      if s>0:rr.append((s,P['roots'][h],h))
     rec[m]=(sorted(rr,key=lambda q:(-q[0],q[1])),top)
    for aa,bb in methods:
     name=k+'/'+aa+'_to_'+bb;ar,ap=rec[aa];br,bp=rec[bb];n=min(len(ar),len(br));a={h for _,_,h in ar[:n]};b={h for _,_,h in br[:n]};stat=Counter(n=n,panels=1,changedA=len(ar),changedB=len(br),overlap=len(a&b),equal_rate_actionsA=0,equal_rate_actionsB=0)
     for sc,qs,cmd in [('AA',a,ap),('AB',a,bp),('BA',b,ap),('BB',b,bp)]:
      ds=[pay[h][cmd[h]] for h in qs];stat[sc]=sum(ds);stat[sc+'_help']=sum(v>0 for v in ds);stat[sc+'_harm']=sum(v<0 for v in ds);stat[sc+'_actual_edits']=sum(acted[h][cmd[h]] for h in qs)
     stat['where']=(stat['BA']-stat['AA']+stat['BB']-stat['AB'])/2;stat['which']=(stat['AB']-stat['AA']+stat['BB']-stat['BA'])/2;assert stat['where']+stat['which']==stat['BB']-stat['AA']
     # Expected result of an outcome-blind uniform subset at this same budget; not a separately enacted controller.
     for key,rr,cm in [('A',ar,ap),('B',br,bp)]:stat[key+'_random_thin_expected']=n/len(rr)*sum(pay[t[2]][cm[t[2]]] for t in rr) if rr else 0.
     out[name].update(stat);parts.append(dict(source=i,panel=j,pair=name,stats=stat))
 data=dict(design='Post hoc. Equal proposed edit counts per source/history/held panel. Top predicted gain chosen before any labels. Ranking ties settled by origin ID, not outcome. AA/BB = own roots and recipe; AB/BA swap recipe at matched roots. Per-outcome full native completions already exist. Not prospective selection or proof of a mechanism advantage.',totals=out,by_panel=parts)
 with (E/'matched_edits.json').open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,indent=1)
if __name__=='__main__':run()

