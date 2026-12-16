"""Exact-arithmetic identity for positive EVSI; replay every formal *decision* on the already paid traces."""
from common413 import *
import actor413_stable as stable
from actor413 import ARMS,features
from zipfile import ZipFile,ZIP_DEFLATED
def check(out):
 M=stable.Actor(P/'fit1'/'actor.npz');tot=Counter();maxdev=Counter();sources={};items=[]
 for i in read(out/'start.json')['ids']:
  count=Counter()
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   ts=traces(dp)
   for k in 'UT':
    cases=read(dp/(k+'_cases.json'))
    for B in read(dp/(k+'_blocks.json')):
     def row(n,j):
      r=cases[n];q,s=r['q'],r['s'];K,X=features(design(ts[k,r['h']],r['g'],r['opts']),r['opts'],r['g'],q,s,r['first_test']['y'][str(q)],r['second_test']['y'][str(s)]);g,c=M.predict(K,X);return n,j,g,c
     qs=[row(n,j) for n,j in B['offers']];target=row(*B['target']);tn,tj=B['target'];b=cases[tn]['b0'];old=B['plan'];new=stable.plan(qs,target,b,old['indices']['uniform']);idx=new['indices']['active'];reo=old['indices']['active'];val=new['criteria'][idx][0];raw=old['criteria'][reo][0];ds=bool((new['dg']>0)!=(new['dc']>0))
     count.update(n=1,disagree=ds,positive=bool(val>1e-12),nonzero=bool(val>0),old_positive=bool(raw>1e-12),old_positive_but_stable_zero=bool(raw>1e-12 and val<=1e-12),old_nonpositive_but_stable_positive=bool(raw<=1e-12 and val>1e-12),active_query_changed=reo!=idx,positive_JS_tiebreak_only=bool(val==0 and new['criteria'][idx][1]>0))
     assert ds or val==0
     for ar,qi in new['indices'].items():
      nr=old['indices'][ar];count['all_role_query_changes']+=int(qi!=nr)
      n,j,g,c=qs[qi];r=cases[n];assert r['last'][ar]==j
      cat=max(0,stable.category(r['third']['y'][str(j)])-1)
      w=.5 if ar=='no_read' else 1. if ar=='context_only' else float(stable.post(stable.five(g[j,:6]),stable.five(c[j,:6]))[cat]);jnew=tj if stable.decision(new['dg'],new['dc'],w) else b
      count['all_role_target_changes']+=int(jnew!=cases[tn]['last'][ar]);maxdev['posterior']=max(maxdev['posterior'],abs(w-B['w'][ar]))
     m=max(abs(sum(v[:6])-1) for pr in [*B['forecasts'],*B['target_f']] for v in pr);maxdev['archived_mass_error']=max(maxdev['archived_mass_error'],m)
     if val<=1e-12:maxdev['false_evsi_when_zero']=max(maxdev['false_evsi_when_zero'],raw)
     items.append([i,dp.name,k,tn,raw,val])
  sources[str(i)]=dict(count);tot.update(count)
 assert tot['all_role_query_changes']==tot['all_role_target_changes']==0
 dump(out/'stable_information.json',dict(counts=tot,maxdiff=maxdev,by_source=sources,per_block=items,freeze=sha(P/'fit1'/'actor.npz'),implementation=sha(P/'actor413_stable.py'),no_new_rollouts=True));print(tot,maxdev)
if __name__=='__main__':check(P/sys.argv[1])

