from exam419 import *
from collections import defaultdict
def fields(rs,h):
 return sum(r['counts'].get(h,0) for r in rs)
def getrows(o,e):
 A=[]
 for r in e['workers']:
  f=o/'stored'/f"{r['i']}.json.gz";assert sha(f)==r['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:A.extend(json.load(g))
 return A
def nums(x):
 x=np.asarray(x);return dict(pos=int((x>1e-12).sum()),neg=int((x< -1e-12).sum()),tie=int((abs(x)<=1e-12).sum()))
def group(z,den,nd):
 if not z:return dict(cases=0,eligible=den)
 n=len(z);I=np.arange(n);ar=np.asarray([v['actions'] for v in z],int);yh=np.asarray([v['Yhalf'] for v in z],float)/16;U=yh.mean(1);P=np.asarray([v['pre'] for v in z]);stop=np.array([v['stop'] for v in z]);base=U[I,stop];iv=np.array([v['i'] for v in z]);wv=np.array([v['w'] for v in z]);cv=np.array([v['receipt'] for v in z]);methods=list(z[0]['picks']);methods=[m for m in methods if all(m in r['picks'] for r in z)];p={m:np.array([v['picks'][m] for v in z],int) for m in methods};states={m:ar[I,:,ss] for m,ss in p.items()};bills=np.asarray([v['step'] for v in z]);masked=P[I,p['pair']];states['masked']=np.tile(masked[:,None],(1,4));states['stop']=np.tile(stop[:,None],(1,4));V={m:U[I[:,None],st] for m,st in states.items()};VA={m:v-base[:,None] for m,v in V.items()};qp=p['pair'];gains=V['switch']-V['repeat'];freqs={}
 for ix,r in enumerate(z):freqs.setdefault((r['i'],r['k'],r['w'],r['inc']),[]).append(ix)
 prop=np.zeros(n)
 for ids in freqs.values():prop[ids]=qp[ids].mean()
 expected=V['repeat']+prop[:,None]*gains;VA['matched_expectation']=expected-base[:,None]
 arm={}
 for m,a in VA.items():
  dd=dict(primary_per_eligible=float(a[:,0].sum()/den),primary_per_funded=float(a[:,0].mean()),four_per_eligible=float(a.mean(1).sum()/den),four_per_funded=float(a.mean()),primary_vs_stop=nums(a[:,0]),tapes_per_eligible=(a.sum(0)/den).tolist())
  if m in p:dd.update(switch=int(p[m].sum()),primary_steps=int(bills[I,0,p[m]].sum()),primary_action_changed_vs_stop=int(np.sum(states[m][:,0]!=stop)))
  arm[m]=dd
 def contrast(m):
  v=VA['pair']-VA[m];d=v[:,0];cha=states['pair'][:,0];other=states.get(m)
  out=dict(primary_delta_per_eligible=float(d.sum()/den),primary_delta_funded=float(d.mean()),primary=nums(d),four_delta_per_eligible=float(v.mean(1).sum()/den),four=nums(v.mean(1)),tapes=(v.sum(0)/den).tolist(),by_source=[dict(i=int(i),tickets=int((iv==i).sum()),primary_sum=float(d[iv==i].sum()),four_sum=float(v[iv==i].mean(1).sum())) for i in range(nd)],early_late_primary_sums=[float(d[wv<8].sum()),float(d[wv>=8].sum())])
  if m in p:out['changed_questions']=int(np.sum(qp!=p[m]))
  if other is not None:
   st=other[:,0];neq=cha!=st;out['changed_final']=int(neq.sum());out['different_but_equal']=int(np.sum(neq & (abs(d)<1e-12)));out['future_halves_delta_per_eligible']=[float(np.sum(yh[I,j,cha]-yh[I,j,st])/den) for j in range(2)]
  return out
 vs={m:contrast(m) for m in arm if m!='pair'}
 g=np.asarray([v['gap'] for v in z]);J=np.asarray([v['joint'] for v in z]);truth=gains.mean(1);Dpred=g[:,0];dact=ar[:,:,0]!=ar[:,:,1];cells=ar[:,:,0]*3+ar[:,:,1];fq=np.stack([(cells==j).mean(1) for j in range(9)],1);sg=1-J[:,[0,4,8]].sum(1)
 def calibration(ids):
  if len(ids)==0:return dict(n=0)
  return dict(n=len(ids),mean_delta=float(truth[ids].mean()),mean_pred=float(Dpred[ids].mean()),observed_disagree=float(dact[ids].mean()),predicted_disagree=float(sg[ids].mean()),nonzero_future_cases=int(np.sum(abs(truth[ids])>1e-12)))
 pred=dict(n=n,observed_different_action_primary=int(dact[:,0].sum()),possible_observed_return_difference_primary=nums(gains[:,0]),four_disagreed=float(dact.mean()),four_return_nonzero=int(np.sum(abs(gains)>1e-12)),four_total=int(gains.size),mse={name:float(np.mean((g[:,j]-truth)**2)) for j,name in enumerate(('pair','ridge','v418','raw','book'))},predicted_disagreed=float(sg.mean()),joint_brier=float(np.mean(np.sum(J**2,1)-2*np.sum(J*fq,1)+1)),old_new_changed_after_first=int((p['book']!=qp).sum()),forecast_bins=[calibration(u) for u in np.array_split(np.argsort(Dpred,kind='stable'),4)],by_first_outcome={str(v):calibration(np.flatnonzero(cv==v)) for v in sorted(set(cv))},by_choice={n:calibration(np.flatnonzero(qp==j)) for j,n in enumerate(('repeat','switch'))})
 examples={}
 for m in ('v418','masked','book'):
  dd=(VA['pair']-VA[m])[:,0]
  for tag,mask in (('better',dd>0),('worse',dd<0)):
   ids=np.flatnonzero(mask)
   if not len(ids):continue
   ix=ids[0];r=z[ix];examples[m+'_'+tag]=dict(i=r['i'],k=r['k'],w=r['w'],u=r['u'],root=r['root'],first_receipt=r['receipt'],first_native_side=r['first'],question_pair=int(qp[ix]),question_control=int((p[m] if m in p else qp)[ix]),action_pair=int(states['pair'][ix,0]),action_control=int(states[m][ix,0]),observed_pair=r['obs'][0],signed_prediction=float(Dpred[ix]),future32=U[ix].tolist(),contrast=float(dd[ix]),tapes_contrast=(VA['pair'][ix]-VA[m][ix]).tolist())
 return dict(cases=n,eligible=den,arms=arm,pair_contrasts=vs,prediction=pred,examples=examples)
def main(o):
 s=read(o/'start.json');e=read(o/'audit.json');assert e['complete'];ws=e['workers'];z=getrows(o,e);nd=len(ws);stats={n:group([v for v in z if v['inc']==inc],fields(ws,key),nd) for inc,n,key in [(0,'initially_open','opened'),(1,'initially_supported','supported')]};phy=Counter();ct=Counter();c=Counter()
 for r in ws:phy.update(r['physical']);ct.update(r['counts']);c.update(r['common_cost'])
 src=P19/('wire_practice' if s['wire'] else 'practice1');pc=Counter();pt=Counter();pp=read(src/'exit.json')
 for r in read(src/'audit.json')['workers']:pc.update(r['counts']);pt.update(r['physical'])
 f=read((P19/('wire_fit' if s['wire'] else 'fit1'))/'exit.json');out=dict(phase='plumbing example' if s['wire'] else 'new blind',utility='native signed terminal utility vs same untreated action; conditional on paid cases; stop-subtracted per eligible includes known zeros for all unfunded; not a game score or success rate',practice=dict(counts=pc,physical=pt,elapsed=pp['wall'],windows=[q['windows'] for q in pp['workers']],worker_seconds=[q['wall'] for q in pp['workers']]),fit=dict(tr=f['tr'],tr_funded=f['tr_funded'],va=f['valid'],total=f['roots'],elapsed=f['wall'],best_epochs=[a['best']['epoch'] for a in f['runs']],updates=[a['updates'] for a in f['runs']],validation=f['validation_ensemble'],validation_old=f['validation_old'],ridge_equivalence=f['ridge']['selected']['equality_max'],prior_identity=f['half_formula_max']),blind=dict(counts=ct,physical=phy,elapsed=read(o/'exit.json')['wall'],common_steps=c,independent_sources=nd,source_denominators=[dict(i=r['i'],counts=r['counts']) for r in ws]),results=stats);dump(o/'result.json',out);print('primary',[(j,v['cases'],v.get('pair_contrasts',{}).get('v418',{}).get('primary_delta_per_eligible')) for j,v in stats.items()])
if __name__=='__main__':main(P19/sys.argv[1])

