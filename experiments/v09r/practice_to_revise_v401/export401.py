"""Export standalone NumPy policy & feedback interface; replay actions from previously saved public traces (no new environment)."""
from pathlib import Path
import json,shutil,gzip,sys,importlib.util
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent;OLD=P.parent/'situated_feedback_v400'
def j(p):return json.loads(p.read_bytes())
def main():
 root=P/sys.argv[1];pw=P/sys.argv[2];pathrun=P/sys.argv[3];out=P/sys.argv[4];out.mkdir();(out/'paths').mkdir()
 for name in ('adapter401.py','policy401.py','course401.py','interpret401.py'):shutil.copyfile(P/name,out/name)
 shutil.copyfile(OLD/'policy400.py',out/'policy400.py')
 for m in ('process','coarse','unread'):shutil.copyfile(pw/(m+'.npz'),out/'paths'/(m+'.npz'))
 sys.path.insert(0,str(out))
 from adapter401 import Agent
 nums=Counter();sources=j(root/'start.json')['cfg']['sources']
 for i in sources:
  ss=root/str(i)
  for k in 'UT':
   dest=out/str(i)/k;dest.mkdir(parents=True);mode=j(OLD/'run2/portable'/str(i)/k/'modes.json')['live'];shutil.copyfile(OLD/'run2/portable'/str(i)/k/(mode[1]+'.npz'),dest/'early.npz');shutil.copyfile(ss/(k+'_last.pkl'),dest/'learnt.pkl');shutil.copyfile(ss/(k+'_last_observer.pkl'),dest/'reader.pkl');sel=j(ss/'selection_before_blind.json')['selected'][k];(dest/'info.json').write_text(json.dumps(dict(selected=sel,shared_first='V400 live',wait_parent='last reviewed incumbent')),encoding='utf8');ag=Agent(out,i,k)
   def read(d,name):
    A={};R={}
    with gzip.open(d/name,'rt',encoding='utf8') as f:
     for l in f:
      if not l.startswith('["'+k+'"'):continue
      y=json.loads(l)
      if y[2]=='anchor':A[y[3]]=y
      if y[2]=='end':R[y[3]]=y
    return A,R
   for d in ss.glob('[0-9]*_blind'):
    A,R=read(d,'native.jsonl.gz');ev=j(d/(k+'_evidence.json'));D=j(d/(k+'_inputs.json'));Z=np.load(d/'public_before.npz');feats=Z[k+'_x'];Z.close()
    for h,rs in ev['full']:
     sid=rs['selected'][0];y=R[sid];a=A[y[4]];g=a[7];ep=ag.begin(feats[h],a[6],g,D['legal'][h]);assert ep.first_request==a[8]
     tr,sub=y[12:14];did=[v[2] for v in tr];nums['whole_roots']+=1
     for t in range(5,len(tr)):
      ss0=ep.act(t,tr[t][0]+[tr[t][1]],sub[:t],did[:t],tr[4][0]);assert ss0==sub[t];nums['action_replayed']+=1
    for c in ev['cases']:
     a=A[c['anchor']];h=a[4];ep=ag.begin(feats[h],a[6],a[7],D['legal'][h]);rec=lambda sid:(R[sid][11],R[sid][12],R[sid][13]);rid=c['raw_slates'][0][1][4];qu=ep.question(a[10],a[11],a[12],a[13],R[rid][12][4][0]);p=c['plans']['adaptive'];assert qu.first_comparison==(c['q'],5);rs,l,r=p['probe_ids'];assert qu.nominate(rec(rs)[0],rec(l),rec(r))==(p['nom'],4);rs,l,r=p['cids'];assert qu.decide(rec(rs)[0],rec(l),rec(r))==p['final'];nums['adaptive_matched']+=1
   for d in (pathrun/str(i)).glob('[0-9]*_blind'):
    A,R=read(d,'paths.jsonl.gz');Z=np.load(d/'public_before.npz');feats=Z[k+'_x'];leg=Z[k+'_legal'];Z.close()
    for c in j(d/'cases.json')[k]:
     a=A[c['anchor']];h=a[4];ep=ag.begin(feats[h],a[6],a[7],leg[h]);rec=lambda sid:(R[sid][11],R[sid][12],R[sid][13]);rs,l,r=c['obs_ids'];ini=R[l][12][4][0]
     for m in ('process','coarse','unread'):
      p=c['proposals'][m];q=ep.question(a[10],a[11],a[12],a[13],ini,method=m);assert q.first_comparison==(c['q'],5);assert q.nominate(rec(rs)[0],rec(l),rec(r))==(p['p'],4);ref0,left,right=p['proof'];v=q.decide(rec(ref0)[0],rec(left),rec(right));assert v==p['choice'];nums['path_'+m]+=1
      # actually execute the entire tested plan on an already recorded fresh deployment path
      rid=c['pathids'][0][1][str(v)];tr,sub=R[rid][12:14];did=[v[2] for v in tr];t=a[10];assert ep.execute_tested(v,tr[t][1])==sub[t]
      for tm in range(t+1,len(tr)):assert ep.act(tm,tr[tm][0]+[tr[tm][1]],sub[:tm],did[:tm],tr[4][0])==sub[tm];nums['path_steps_replayed']+=1
 (out/'replay.json').write_text(json.dumps(nums),encoding='utf8');print(dict(nums))
if __name__=='__main__':main()
