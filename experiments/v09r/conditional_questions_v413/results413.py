from common413 import *
from actor413 import *
from collections import defaultdict
import math
def pay(r,j,col=1):return float(np.mean([t['y'][str(j)][col] for t in r['future']])) if j>=0 else 0.
def predscore(fst,r,j,w):
 g,c=np.array(fst)[:,:6];p=five(g)*(1-w)+five(c)*w;cs=[category(t['y'][str(j)]) for t in r['future']];assert len(cs)==8
 cls=np.maximum(0,np.asarray(cs)-1);true=(cls>=3).astype(float)
 return {'goal_brier':float(np.mean((true-(p[3]+p[4]))**2)),'logloss':float(-np.log(p[cls]).mean()),'goal_flip_rate':float(true.mean()),'predict_goal_flip':float(p[3]+p[4])}
def calc(out):
 aud=read(out/'audit.json');start=read(out/'start.json');nfull=Counter();flow={a:Counter() for a in ARMS};diag=Counter();mech={a:Counter() for a in ARMS if a!='v411'};sc=defaultdict(Counter);by={};records=[];example=None;root_obs=Counter();offer_perf=defaultdict(Counter);sval=defaultdict(list);upstream=Counter();physical=Counter();training=read(P/'fit1'/'exit.json')
 for src in aud['by_source']:
  i=src['i'];nfull.update(src['counts']);physical.update(src['physical']);ff={a:Counter() for a in ARMS}
  for a in ARMS:flow[a].update(src['cost'][a]);ff[a].update(src['cost'][a])
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   us=read(dp/'usage413.json');upstream.update(us['upstream']);upstream.update(us['aux'])
   for k in 'UT':
    cases=read(dp/(k+'_cases.json'));bl=read(dp/(k+'_blocks.json'))
    for r in cases:
     if 'q' not in r:continue
     if r['n']<16:
      diag['eligible_anchor']+=1;diag['anchor_with_pending']+=bool(r['pending']);diag['pending_edits']+=len(r['pending'])
     for a in ARMS:
      j=r['final'][a];v=pay(r,j);g=pay(r,j,2);c=dict(n=1,delta=v,delta_goal=g,kept=j>=0,bad=v<0,good=v>0,flat_kept=j>=0 and v==0,whole_diff_vs_v411=j!=r['final']['v411'],third_diff_vs_v411=r['last'][a]!=r['b0'])
      ff[a].update(c);flow[a].update(c)
    for B in bl:
     an,aj=B['anchor'];tn,tj=B['target'];r=cases[tn];qs=B['offers'];p=B['plan'];dg,dc=p['dg'],p['dc'];s=r['b0'];nA=r['last']['active'];nI=r['last']['no_read'];iA=p['indices']['active'];v=pay(r,r['final']['active']);vi=pay(r,r['final']['no_read']);z=v-vi
     diag.update(groups=1,offers=len(qs),three=len(qs)==3,disagree=(dg>0)!=(dc>0),positive_evsi=p['criteria'][iA][0]>1e-12,active_diff_random=iA!=p['indices']['uniform'],active_diff_local=iA!=p['indices']['local_only'],active_target_change=nA!=nI,active_whole_change=r['final']['active']!=r['final']['no_read'],target_gain=z,target_better=z>0,target_worse=z<0,target_tie=z==0,active_abs_cred_shift=abs(B['w']['active']-.5),cred_shift_gt_01=abs(B['w']['active']-.5)>.1)
     for qi,(qn,qj) in enumerate(qs):
      qr=cases[qn];qc=[category(f['y'][str(qj)]) for f in qr['future']];qsel={a:p['indices'][a]==qi for a in ('active','uniform','local_only')}
      for arm,used in {'all_offers':True,**qsel}.items():
       if used:offer_perf[arm].update(n=1,local=float(np.mean(np.asarray(qc)==1)),goal=float(np.mean(np.asarray(qc)>=4)),terminal=float(np.mean(np.asarray(qc)>=2)),edit_pos=pay(qr,qj))
     for a in mech:
      o=B['obs'][a];m=mech[a];cat=category(o);c={('receipt_'+str(cat)):1}
      m.update(c);m.update(n=1,query_not_default=qs[p['indices'][a]][1]!=cases[qs[p['indices'][a]][0]]['b0'],target_try=r['last'][a]==tj,target_keep_j=r['final'][a]==tj,target_net=pay(r,r['final'][a]),target_delta_vs_noread=pay(r,r['final'][a])-vi,belief_weight=B['w'][a])
     records.append(dict(i=i,k=k,g=r['g'],f=B['target_f'][0],r=r,j=tj,w=B['w'],block=B))
     if example is None and nA!=nI:
      qn,qj=qs[iA];ex=dict(source=i,track=k,wave=dp.name,anchor_rt=cases[an]['rt'],query_rt=cases[qn]['rt'],target_rt=r['rt'],program=B['program'],paid_obs=B['obs']['active'],cred_before=.5,cred_after=B['w']['active'],dg=dg,dc=dc,default_edit=r['opts'][s],probe_menu_size=len(qs),third_before=nI,third_after=nA,whole_before=r['final']['no_read'],whole_after=r['final']['active'],own_target_receipt_before=r['third']['y'][str(nI)],own_target_receipt_after=r['third']['y'][str(nA)],held_net_before=vi,held_net_after=v);example=ex
  by[str(i)]={a:dict(n=ff[a]['n'],delta=ff[a]['delta'],per=ff[a]['delta']/ff[a]['n']) for a in ARMS}
 groups=defaultdict(list)
 for ri,u in enumerate(records):groups[u['i'],u['k'],u['g']].append(ri)
 for grp in groups.values():
  for a,b in zip(grp,grp[1:]+grp[:1]):records[a]['rot']=records[b]['w']['active'];diag['rotation_singleton']+=len(grp)==1
 for a in records:
  ws={'generic':0.,'conditional':1.,'equal':.5,'rotated':a['rot'],**a['w']}
  for name,w in ws.items():
   met=predscore(a['f'],a['r'],a['j'],w);sc[name].update(met);sc[name]['n']+=1;sval[a['i'],name].append(met)
 source_stats={}
 for iS in by:
  i=int(iS);sg={n:(np.mean([m['goal_brier'] for m in sval[i,n]]) if sval[i,n] else None) for n in ('active','rotated','equal','conditional','generic')};source_stats[iS]=sg
 def avg(s):
  n=s['n'];return {k:v/n for k,v in s.items() if k!='n'}
 comp={}
 for other in ('v411','no_read','uniform','local_only','context_only'):
  diff=np.array([v['active']['per']-v[other]['per'] for v in by.values()])
  comp[other]=dict(source_diff=diff.tolist(),sources_higher=int((diff>0).sum()),sources_lower=int((diff<0).sum()),sources_equal=int((diff==0).sum()),pooled_per_fail=(flow['active']['delta']-flow[other]['delta'])/nfull['eligible'])
 return dict(counts=nfull,training={k:training[k] for k in ('program_examples','six_class_observations','parameters','wall','freeze')},exam_seconds=read(out/'exit.json')['wall'],physical=physical,common_setup=upstream,flow=flow,comparison=comp,mechanism=diag,groups=mech,forecasts={n:avg(s) for n,s in sc.items()},offers={n:avg(s) for n,s in offer_perf.items()},by_source=by,by_source_target_brier=source_stats,first_changed_case=example)
if __name__=='__main__':
 out=P/sys.argv[1];res=calc(out);dump(out/'metrics.json',res);print(json.dumps({k:res[k] for k in ('counts','comparison','mechanism')},indent=1))

