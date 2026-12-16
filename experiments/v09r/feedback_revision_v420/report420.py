from exam420 import *
from actor420 import VAL,DU,FOLD
def readrows(out):
 audit=read(out/'audit.json');Z=[]
 for w in audit['workers']:
  f=out/'stored'/f"{w['i']}.json.gz";assert w['sha']==sha(f)
  with gzip.open(f,'rt',encoding='utf8') as s:Z.extend(json.load(s))
 return Z
def count(d):
 a=np.asarray(d);return dict(better=int((a>1.e-12).sum()),worse=int((a< -1.e-12).sum()),equal=int((abs(a)<=1.e-12).sum()))
def analyze(Z,den,kappa,detail=True):
 if not Z:return dict(n=0,eligible=den)
 n=len(Z);I=np.arange(n);K=np.arange(4);C=[r['card'] for r in Z];O=np.asarray([r['obs'] for r in Z]);j=np.array([c['ask'] for c in C]);s=np.array([c['first'] for c in C]);first=np.array([c['firstobs'] for c in C]);ri=np.array([c['inc'] for c in C]);source=np.array([r['i'] for r in Z]);null=np.array([c['old_null'] for c in C]);yes=np.asarray([c['allowed'] for c in C],bool);rr=DU[first,None]*DU[O];pen=(s==j)&(rr[:,0]<0);ntp=(s==j)&(DU[first]<0)&(DU[O[:,0]]>0);posneg=(s==j)&(DU[first]>0)&(DU[O[:,0]]<0)
 hist=np.asarray([r['Yhalf'] for r in Z],float)/16;ef=hist.mean(1);um=ef@VAL;uh=hist@VAL;vv=np.column_stack((np.zeros(n),um));vvh=np.concatenate((np.zeros((n,2,1)),uh),axis=-1);best=np.maximum(0.,np.where(yes,um,-np.inf).max(1));actions={m:np.array([[t[m] for t in r['actions']] for r in Z]) for m in C[0]['routes']};stop=np.array([c['oldstop'] for c in C]);ne0=np.array([c['newstop'] for c in C]);actions.update(old_stop=np.repeat(stop[:,None],4,axis=1),new_stop=np.repeat(ne0[:,None],4,axis=1));val={m:vv[I[:,None],a+1] for m,a in actions.items()};v0=val['old_stop'];base={m:v-v0 for m,v in val.items()};fullbills=int(sum(r['cost'][0] for r in Z));out={}
 for m in actions:
  a=actions[m];a0=a[:,0];gain=base[m];out[m]=dict(primary_vs_old_stop_funded=float(gain[:,0].mean()),primary_vs_old_stop_eligible=float(gain[:,0].sum()/den),four_vs_old_stop_funded=float(gain.mean()),retained_candidate=int((a0>=0).sum()),primary_steps=fullbills if m not in ('old_stop','new_stop') else 0,different_from_oldstop=int((a0!=stop).sum()))
 def contrast(m,other):
  a=actions[m];b=actions[other];x=val[m];y=val[other];v=x-y;ch=a[:,0]!=b[:,0];d=v[:,0];bw=np.abs(y[:,0]-best)<1e-12;aw=np.abs(x[:,0]-best)<1e-12;src=[dict(i=int(i),n=int((source==i).sum()),sum=float(d[source==i].sum()),sum_four=float(v[source==i].mean(1).sum())) for i in sorted(set(source))];h=[float(np.mean(vvh[I,k,a[:,0]+1]-vvh[I,k,b[:,0]+1])) for k in (0,1)]
  return dict(primary_mean=float(d.mean()),primary_per_eligible=float(d.sum()/den),four_mean=float(v.mean()),different_action=int(ch.sum()),change_but_tied=int((ch&(abs(d)<1e-12)).sum()),counts=count(d),was_not_best_now_best=int((~bw&aw).sum()),was_best_now_not=int((bw&~aw).sum()),was_tied_best_now_not=int((bw&~aw&(np.sum((abs(vv-best[:,None])<1.e-12)&np.column_stack([np.ones(n,bool),yes]),1)>1)).sum()),replications=v.mean(0).tolist(),future_halves=h,sources=src)
 pairs=[('new','old'),('new','new_mask'),('old','old_mask'),('new','empirical'),('new','conjugate'),('newprior_olddelta','old'),('new','newprior_olddelta'),('oldprior_newdelta','old'),('new_mask','old_mask'),('new','old_stop'),('conjugate','old'),('conjugate','old_mask')];comp={m+'_vs_'+b:contrast(m,b) for m,b in pairs}
 po=np.array([c['old_p'] for c in C]);pn=np.array([c['new_p'] for c in C]);co=np.array([c['old_c'] for c in C]);cn=np.array([c['new_c'] for c in C]);old0=(po[:,:,None,None]*co).sum(1);new0=(pn[:,:,None,None]*cn).sum(1);cg=np.stack([conjugate(old0[a],j[a],kappa) for a in I]);dist={'old':(po,co,old0),'new':(pn,cn,new0),'conjugate':(po,cg,old0)}
 def errstats(v,pre,subset):
  e=um[:,None,:]-v;e0=um-pre;err=e**2;before=e0**2;g=before[:,None,:]-err
  if subset=='ask':err=err[I,:,j];before=before[I,j];g=g[I,:,j];z=(v-pre[:,None])[I,:,j];res=e0[I,j]
  else:err=err.mean(2);before=before.mean(1);g=g.mean(2);z=v-pre[:,None];res=e0
  a=g[:,0];gradprod=z*res[:,None];sq=z*z;assert np.max(abs(np.mean(2*gradprod[:,0]-sq[:,0])-a.mean()))<2e-9
  return dict(pre_mse=float(before.mean()),read_mse=float(err[:,0].mean()),read_gain=float(a.mean()),gain_four=float(g.mean()),abs_update_primary=float(np.mean(abs(z[:,0]))),update_square=float(np.mean(sq[:,0])),update_alignment=float(np.mean(gradprod[:,0])),case_gain=count(a))
 preds={};current={}
 for m,(p,c,prior) in dist.items():
  cp=c[I[:,None],O];mu=cp@VAL;pres=prior@VAL;current[m]=(mu,pres);gp=np.log(np.maximum(prior,1e-30));g=np.log(np.maximum(cp,1e-30));priorlog=-np.mean(np.sum(gp*ef,-1));postlog=-np.mean(np.sum(g[:,0]*ef,-1));b0=1+np.square(prior).sum(-1)-2*(prior*ef).sum(-1);b1=1+np.square(cp[:,0]).sum(-1)-2*(cp[:,0]*ef).sum(-1)
  preds[m]=dict(both=errstats(mu,pres,'both'),queried=errstats(mu,pres,'ask'),future_logloss_pre=float(priorlog),future_logloss_read=float(postlog),future_brier_pre=float(b0.mean()),future_brier_read=float(b1.mean()),visible_logloss_primary=float(-np.log(np.maximum(p[I,O[:,0]],1.e-30)).mean()),queried_future_single_draw_mse=float(((ef[I,j]*(VAL[None,:]-mu[I,0,j,None])**2).sum(-1)).mean()))
 a,ma=current['new'];b,mb=current['old'];em=np.array([c['emp_values'] for c in C])[I[:,None],O];ep=np.array([c['emp_pre'] for c in C])
 for m,pr,post in [('newprior_olddelta',ma,ma[:,None]+b-mb[:,None]),('oldprior_newdelta',mb,mb[:,None]+a-ma[:,None]),('empirical',ep,em)]:
  preds[m]=dict(both=errstats(post,pr,'both'),queried=errstats(post,pr,'ask'))
 gain=(preds['new']['both']['read_gain']-preds['old']['both']['read_gain']);gainq=preds['new']['queried']['read_gain']-preds['old']['queried']['read_gain']
 result=dict(n=n,eligible=den,paid_steps=fullbills,arms=out,comparisons=comp,forecast=preds,extra_read_gain_both=gain,extra_read_gain_queried=gainq)
 if not detail:return result
 def slim(ix):
  if not len(ix):return dict(n=0)
  v=analyze([Z[b] for b in ix],len(ix),kappa,False);return dict(n=v['n'],new_vs_old=v['comparisons']['new_vs_old'],new_vs_new_mask=v['comparisons']['new_vs_new_mask'],old_vs_old_mask=v['comparisons']['old_vs_old_mask'],new_vs_conjugate=v['comparisons']['new_vs_conjugate'],forecast={m:v['forecast'][m]['queried'] for m in ('new','old','conjugate','oldprior_newdelta')},extra_read_gain_queried=v['extra_read_gain_queried'])
 result['strata']={m:slim(np.flatnonzero(mask)) for m,mask in [('old_unresponsive',null),('old_responsive',~null),('same_candidate_sign_reversal',pen),('same_negative_then_positive',ntp),('same_positive_then_negative',posneg),('second_receipt_tied',DU[O[:,0]]==0)]}
 examples={}
 def ex(ix):
  b=int(ix);r=Z[b];t=O[b,0];ret={n:int(a[b,0]) for n,a in actions.items()};return dict(id=r['root'],i=r['i'],k=r['k'],w=r['w'],u=r['u'],first_side=int(s[b]),paid_side=int(j[b]),first_sign=int(DU[first[b]]),second_sign=int(DU[t]),second_token=int(t),old_null=bool(null[b]),old_before=mb[b].tolist(),old_after=current['old'][0][b,0].tolist(),new_before=ma[b].tolist(),new_after=current['new'][0][b,0].tolist(),keep=ret,held_halves=uh[b].tolist(),held_mean=um[b].tolist())
 delta=val['new'][:,0]-val['old'][:,0];read=val['new'][:,0]-val['new_mask'][:,0]
 for tag,mask in [('null_better_from_read',null&(delta>0)&(read>0)),('null_worse_from_read',null&(delta<0)&(read<0)),('counter_better_from_read',pen&(delta>0)&(read>0)),('counter_worse_from_read',pen&(delta<0)&(read<0)),('read_better',read>0),('read_worse',read<0),('new_better',delta>0),('new_worse',delta<0)]:
  if mask.any():examples[tag]=ex(np.flatnonzero(mask)[0])
 result['examples']=examples;return result
def main(out):
 s=read(out/'start.json');wire=s['wire'];e=read(out/'audit.json');z=readrows(out);pat=P20/('wire_practice' if wire else 'practice1');ex=read(pat/'exit.json');fit=read((P20/('wire_fit' if wire else 'fit1'))/'exit.json');pc=Counter();cc=Counter();ph=Counter();cost=Counter();pp=Counter()
 for a in read(pat/'audit.json')['workers']:pc.update(a['counts']);pp.update(a['physical'])
 for a in e['workers']:cc.update(a['counts']);ph.update(a['physical']);cost.update(a['common_cost'])
 outdata=dict(wire=wire,practice=dict(wall=ex['wall'],counts=pc,physical=pp,windows=[r['windows'] for r in ex['workers']]),fit={k:fit[k] for k in ('wall','fit_seconds','train','train_new','train_archive','train_funded','validation','validation_open','validation_supported','ensemble','old','conjugate','anchor_error')},models=[dict(epoch=a['best']['epoch'],steps=a['updates'],params=a['params']) for a in fit['runs']],blind=dict(wall=read(out/'exit.json')['wall'],counts=cc,physical=ph,common_steps=cost,source_denominators=[a['counts'] for a in e['workers']]),results={n:analyze([r for r in z if r['card']['inc']==h],cc[key],fit['conjugate']['kappa']) for n,h,key in [('open',0,'opened'),('supported',1,'supported')]})
 dump(out/'result.json',outdata);print('complete',[(g,v['n'],v.get('extra_read_gain_queried'),v.get('comparisons',{}).get('new_vs_old',{}).get('primary_mean')) for g,v in outdata['results'].items()])
if __name__=='__main__':main(P20/sys.argv[1])

