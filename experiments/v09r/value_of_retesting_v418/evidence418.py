"""Mechanism measurements only, from already-sealed native decisions; no fitting or trial."""
from pathlib import Path
import numpy as np,json,gzip
from collections import defaultdict
D=Path(__file__).resolve().parent
def score(r,s):return 0 if s<0 else r['Y16'][s]/16
def desc(rows):
 if not rows:return {'n':0}
 col=lambda k:np.array([e[k] for r,e in rows],float)
 tested=lambda k:np.array([e[k][e['s']] for r,e in rows]);effect=np.array([score(r,e['decision'])-score(r,e['mask']) for r,e in rows]);frombefore=np.array([score(r,e['decision'])-score(r,e['old']) for r,e in rows]);bg=col('good_prior');ag=col('good_post');bb=col('bad_prior');ab=col('bad_post');futuregood=np.array([r['future_good'][e['s']]/16 for r,e in rows]);futurebad=np.array([r['future_bad'][e['s']]/16 for r,e in rows]);tg=np.array([score(r,e['s']) for r,e in rows])
 return dict(n=len(rows),bid=float(col('bid').mean()),realized_gain_over_stop=float(frombefore.mean()),realized_gain_over_mask=float(effect.mean()),paired_sum=float(effect.sum()),better=int((effect>0).sum()),worse=int((effect<0).sum()),tie=int((effect==0).sum()),prior_value=float(tested('prior').mean()),post_value=float(tested('v').mean()),tested_future_mean=float(tg.mean()),raises_but_not_above_zero=int(((tested('prior')<tested('v'))&(tested('v')<=0)).sum()),bad_prior=float(bb.mean()),bad_post=float(ab.mean()),actual_bad=float(futurebad.mean()),good_prior=float(bg.mean()),good_post=float(ag.mean()),actual_good=float(futuregood.mean()),lower_bad_without_more_good=int(((ab<bb)&(ag<=bg)).sum()),lower_bad_and_more_good=int(((ab<bb)&(ag>bg)).sum()),expected_flip=float(col('flip_forecast').mean()),actual_flip=float(np.mean([e['decision']!=e['mask'] for r,e in rows])))
def parts(rs):
 z=[(r,e) for r,e in rs if e['terminal']==0];cross=[(r,e) for r,e in z if e['mask']<0 and e['decision']>=0];return dict(all=desc(rs),neutral=desc(z),neutral_new_adopt=desc(cross),neutral_by_signature={str(j):desc([(r,e) for r,e in z if e['receipt']==j]) for j in range(2,6)})
def anytime(rs):
 win=defaultdict(list)
 for r in rs:win[(r['i'],r['k'],r['w'])].append(r)
 ans=[]
 for b in range(8):
  out={n:dict(total=0.,tickets=0,steps=0) for n in ('old','new','old_matched','new_matched')}
  for group in win.values():
   es={g:sorted([(r,e) for r in group for e in r['events'] if e['group']==g and e['b']<=b],key=lambda t:(t[1]['b'],t[1]['slot'])) for g in ('old','new')};m=min(len(es['old']),len(es['new']))
   for g in ('old','new'):
    for name,rr in [(g,es[g]),(g+'_matched',es[g][:m])]:
     states={};v=out[name];v['tickets']+=len(rr);v['steps']+=sum(e['steps'] for r,e in rr)
     for r,e in rr:states[r['u']]=score(r,e['emp' if g=='old' else 'decision'])
     v['total']+=sum(states.values())
  for v in out.values():v['effect_per_case']=v['total']/len(rs)
  ans.append(dict(batch=b,**out))
 return ans
def main():
 o=D/'exam1';d=json.loads((o/'audit.json').read_text());xs=[]
 for a in d['workers']:
  with gzip.open(o/'stored'/f"{a['i']}.json.gz",'rt',encoding='utf8') as f:xs.extend(json.load(f))
 obj={}
 for k,inc in [('open',0),('supported',1)]:
  xx=[r for r in xs if r['inc']==inc];obj[k]={}
  for g in (['new','common','optional','random'] if inc==0 else ['common','optional','random']):
   rr=[(r,e) for r in xx for e in r['events'] if e['group']==g];obj[k][g]=parts(rr)
  def pos(r):return max(r['second_bids'])>0
  def selected(r):return any(e['group']=='optional' for e in r['events'])
  def neutral(r):return next(e['terminal'] for e in r['events'] if e['group']=='common')==0
  windows={(r['i'],r['k'],r['w']):r['window_stratum_quota'] for r in xx}
  obj[k]['allocation']={'cases':len(xx),'positive_offers':sum(pos(r) for r in xx),'nonpositive_offers':sum(not pos(r) for r in xx),'positive_but_unfunded':sum(pos(r) and not selected(r) for r in xx),'granted':sum(selected(r) for r in xx),'ceiling':sum(windows.values()),'cases_in_zero_quota_windows':sum(r['window_stratum_quota']==0 for r in xx),'after_neutral':sum(neutral(r) for r in xx),'nonpositive_after_neutral':sum(neutral(r) and not pos(r) for r in xx),'positive_after_neutral':sum(neutral(r) and pos(r) for r in xx),'granted_after_neutral':sum(neutral(r) and selected(r) for r in xx)}
  if inc==0:obj[k]['prefixes']=anytime(xx)
 (o/'evidence.json').write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf8')
 print('open, actual terminal ties, adopted after reading',obj['open']['common']['neutral_new_adopt'])
if __name__=='__main__':main()

