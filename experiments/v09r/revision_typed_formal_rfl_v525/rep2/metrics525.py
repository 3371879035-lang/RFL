"""Reconstruct monetary-equivalent failures, independent-winner fits, seven-slot sets and outcomes. No simulator or learner."""
from audit525 import raw,read,ci,chain,check
from verifyPost import audit_post,decisions
from verifyA import budget,verify_episode,traincheck
from verifyP import replay
from collections import Counter
import numpy as np

def sig(v,b):
 r,j,lo,hi,d=b
 ix=tuple(t for t,(x,a,u) in enumerate(zip(v['state'],v['request'],v['submitted'])) if r==a and d!=u and lo<=(*x,t)[j]<=hi)
 pressure=[x[5]-x[2] if v['bit']==2 else x[0]+x[4] for x in v['state']]
 median=sorted(pressure)[len(pressure)//2]
 cells={(int(pressure[t]>=median)+2*int((d>v['submitted'][t])==(v['bit']==2))+4*int(2*t>=len(pressure))) for t in ix}
 return ix[0],d,j,ix,cells
def select7(v,pool,score,table):
 keys=[sig(v,q[1]) for q in pool]
 base=np.exp(-np.logaddexp(0.,-score.astype(float)));chosen=[]
 for _ in range(7):
  j=int(base.argmax());chosen.append(j)
  t,y,l,I,occupied=keys[j]
  for i,(u,b,k,J,cells) in enumerate(keys):
   code=4 if b==y and J==I else 3 if b==y and u==t else 2 if u==t else 1 if b==y else 0
   j0=code*2+int(k==l)
   if len(table)==30:j0=j0*3+(2 if cells<=occupied else int(bool(cells&occupied)))
   base[i]*=1-table[j0]
  base[chosen]=-1
 return chosen,keys
def contrast(vals):
 return ci(vals) if len(vals)>1 else dict(n=len(vals),mean=np.mean(vals) if len(vals) else None)
def covers(m,tag="T"):
 from pathlib import Path
 table=read('coverage.json')
 if Path('replica.json').exists():
  data=raw('axes.pkl');assert [x[0] for x in data]==read('roots.json')['ceiling']+read('extra.json')
  ax=np.zeros((2,3),int)
  for _,stats,items in data:
   for i,n,h in items:ax[i-1]+=[int(n>0),n,h]
  temp=float(np.load('r.npz')['temp'])
 else:ax=None;temp=1.
 cases=raw(tag+'.cover');scores=raw(tag+'.cgrade');assert [h['r'] for h in cases]==m['cover_test' if tag in ('T','V') else 'chain']
 diagnostics=[];rows=[];first=Counter();origins=Counter();end=Counter()
 for h,proof in zip(cases,scores,strict=True):
  o=h['o'];origins[o['bit']]+=1
  if o['bit']!=0:assert not proof;continue
  a=h['a'];v=h['receipt'];opts,p=h['first'];assert a==opts[p.argmax()]
  first[str(a)]+=1;end[v['bit']]+=1
  verify_episode(o,());verify_episode(v,a)
  if not proof:
   assert v['bit'] not in (1,2) or v['executed']==o['executed']
   continue
  assert v['bit'] in (1,2) and len(proof)==32
  pool,w=h['second'];chosen,keys=select7(v,pool,w,table['table'][str(v['bit'])])
  assert chosen==h['coverage'] and len(set(chosen))==7 and all(q[:1]==a for q in pool)
  top=np.argsort(-w,kind='stable')[:7].tolist()
  old,_=select7(v,pool,w,table['baseline'][str(v['bit'])])
  term=h['terminal'];menu=term['menu']
  assert menu==list(dict.fromkeys([a,()]+[q for j in chosen for q in [pool[j][1:],pool[j]]]))
  if 'proc' in term:
   from scipy.special import expit
   proc=expit(term['proc'].astype(float));gate=proc[:,3:5]
   full=expit(term['raw'].astype(float));summ=expit(term['sx'].astype(float))
   mix=summ[:,5:7]+gate*(proc[:,5:7]-summ[:,5:7])
   if 'parts' in term:
    assert len(term['parts'])==3
    pp,ss,ff=[expit(np.array(v,dtype=float)) for v in zip(*term['parts'])]
    mix=(ss[:,:,5:7]+pp[:,:,3:5]*(pp[:,:,5:7]-ss[:,:,5:7])).mean(0)
    for part,k in [(pp,proc),(ss,summ),(ff,full)]:
     expected=part[:,:,:9].mean(0)
     if k is proc:
      temperatures=[np.load('rep%d/r.npz'%i)['temp'] for i in [1,2,3]]
      expected[:,2]=np.mean([expit(t[0][:,2]/w) for t,w in zip(term['parts'],temperatures,strict=True)],0)
     assert np.allclose(expected,k[:,:9],atol=5e-7)
   else:assert Path('replica.json').exists()
   assert np.allclose(full[:,5:7],mix,atol=5e-7)
   u=np.asarray([p['menu_bits'] for p in proof])
   assert u.shape==(32,16) and np.isin(u,[0,1,2,3]).all()
   for i,y in enumerate(proof):
    assert u[i,term['j']]==y['challenger']['bit']
    for k in ['pick','summary','ref']:assert u[i,term[k]]==y['decisions'][k][-1]['bit']
   baseline=u[:,:1]==3;y=u[:,1:]==3
   actual=np.stack([~baseline&y,baseline&~y],axis=2).astype(float)
   strict=(u[:,1:2]==0)&np.isin(u[:,0:1],[1,2])&np.isin(u[:,2::2],[1,2])&(u[:,3::2]==3)
   assert np.array_equal(strict,[[j in p['wins'].get(0,[]) for j in chosen] for p in proof])
   def score_view(v):
    p=v[1:,5:7];net=p[:,0]-p[:,1]
    idx=int(net.argmax())+1
    return dict(brier=((p-actual)**2).mean((0,1)),nom=idx,strict=int(strict[:,idx//2-1].sum()) if idx>=3 and idx%2 else 0,
     gain=int((u[:,idx]==3).sum()-baseline.sum()))
   jx=int(full[3::2,11].argmax())
   diagnostics.append(dict(root=h['r'],gate=gate[1:].mean(0),full=score_view(full),summary=score_view(summ),proc=score_view(proc),
     support_wins=int(strict[:,jx].sum()),retrieval_support_brier=np.mean((strict-full[3::2,11])**2),same_tape_max=int((u==3).sum(0).max())))
  pred=term['raw'];value=pred[:,9].copy();value[0]=0;value[pred[:,2]<pred[0,2]]=-np.inf
  assert term['ref']==value.argmax()
  pro=1/(1+np.exp(-np.clip(pred[:,2]/np.float32(temp),-30,30)))
  utility=pro-pro[0]
  assert term['pick'] in (0,term['j'])
  assert term['summary']==term['sinfo']['pick']
  ext,_=select7(v,pool,term['w2'],table['table'][str(v['bit'])])
  assert term['old_ids']==np.argsort(-term['w2'],kind='stable')[:7].tolist()
  dm,dx=term['brief']
  assert not dm[:,42:234].any() and not dx[:,83:].any()
  assert ext==term['other_ids'] and len(set(ext))==7
  for alt,slots in (('ordinary',ext),('reverse',ext),('accessible',chosen),('topstrong',term['old_ids'])):
   arm=term[alt]
   assert arm['menu']==[a,()]+[q for j in slots for q in [pool[j][1:],pool[j]]]
   assert arm['pick'] in (0,arm['j'])
  best=menu[term['pick']]
  groups=lambda ids:len(set(keys[i][:2] for i in ids))
  row=dict(root=h['r'],axis=v['bit'],n=len(pool),replica=0,oracle=0,base=0,cover=0,ng0=groups(top),ng1=groups(chosen),ng2=groups(old),legacy=0,ref=0,pick=0,ref_AB=int(len(menu[term['ref']])==2),pick_AB=int(len(menu[term['pick']])==2),wins=[0,0],AO=[0,0],pred=pro[:2].tolist(),netRH=[0,0],choice=("A" if best==a else "O" if not best else "AB" if len(best)==2 else "B"),hit_ids=[],summary=0,swins=0,firsthit=0,ordinary=0,reverse=0,reverseY=0,topstrong=0,topstrongY=0,accessible=0,ordinaryY=0,accessibleY=0,strongpool=0,internal_same=term['pick']==term['ref'],shared_same=term['pick']==term['accessible']['pick'],external_same=best==term['ordinary']['menu'][term['ordinary']['pick']])
  for tape,f in enumerate(proof,701):
   row['replica']+=int(0 in f['a']);hit=f['wins'].get(0,[])
   for ei,key in enumerate(('ref','pick','summary','ordinary','accessible','topstrong','reverse')):
    trials=f['decisions'][key];u=menu[term[key]] if ei<3 else term[key]['menu'][term[key]['pick']]
    assert trials[:2]==f['decisions']['pick'][:2]
    for q,obs in zip(((),a,u[1:],u),trials,strict=True):verify_episode(obs,q)
    yy=[obs['bit'] for obs in trials]
    if ei>2:row[key+'Y']+=int(yy[3]==3)
    elif ei==2:row['swins']+=int(yy[3]==3)
    else:row['wins'][ei]+=int(yy[3]==3)
    if ei==1:
     row['AO'][0]+=int(yy[1]==3);row['AO'][1]+=int(yy[0]==3)
     row['netRH'][0]+=int(yy[1]!=3 and yy[3]==3)
     row['netRH'][1]+=int(yy[1]==3 and yy[3]!=3)
    def diff(x,y):return any(g!=b for g,b in zip(trials[x]['executed'],trials[y]['executed']))
    strict=len(u)==2 and yy[0]==0 and yy[1] in (1,2) and yy[2] in (1,2) and yy[3]==3 and all(diff(j,k) for j,k in ((0,1),(0,2),(1,3),(2,3)))
    assert strict==(len(u)==2 and pool.index(u) in hit)
    row[key]+=int(strict)
    if strict and key=='pick':row['hit_ids'].append(tape)
   if not hit:continue
   row['strongpool']+=int(not set(ext).isdisjoint(hit))
   row['legacy']+=int(not set(old).isdisjoint(hit))
   assert 0 in f['a'] and f['possible'] and f['o'][0]==0
   i,j,vs=f['examples'];assert i==0 and j in hit
   for v0,u in zip(vs,[(),a,pool[j][1:],pool[j]]):replay(v0,u)
   assert vs[0]['bit']==0 and vs[1]['bit'] in (1,2) and vs[2]['bit'] in (1,2) and vs[3]['bit']==3
   for i,j in ((0,1),(0,2),(1,3),(2,3)):assert any(a!=b for a,b in zip(vs[i]['executed'],vs[j]['executed']))
   row['oracle']+=1;row['firsthit']+=int(chosen[0] in hit)
   row['base']+=int(not set(top).isdisjoint(hit));row['cover']+=int(not set(chosen).isdisjoint(hit))
  rows.append(row)
 def totals(z):
  return dict(n=len(z),groups=[sum(r[k] for r in z) for k in ('ng0','ng1','ng2')],tapes=[sum(r[k] for r in z) for k in ('replica','oracle','base','cover','legacy','ref','pick')],roots=[sum(r[k]>0 for r in z) for k in ('replica','oracle','base','cover','legacy','ref','pick')])
 from scipy.stats import binomtest
 plus=sum(x['pick']>0 and not x['ref'] for x in rows)
 minus=sum(x['ref']>0 and not x['pick'] for x in rows)
 exact=binomtest(plus,plus+minus,.5,alternative='greater').pvalue if plus+minus else 1.
 def decision(group):
  if not group:return dict(n=0)
  actual=np.array([x['AO'] for x in group]);belief=np.array([x['pred'] for x in group])
  gain=np.array([x['wins'][1]-x['AO'][0] for x in group])
  return dict(n=len(group),AO=actual.sum(0),pred=belief.mean(0),AOdiff=contrast((actual[:,0]-actual[:,1])/32),
   wins=np.array([x['wins'] for x in group]).sum(0),rescue_harm=np.array([x['netRH'] for x in group]).sum(0),gain=gain.sum(),change=contrast(gain/32))
 choices=Counter(x['choice'] for x in rows)
 post=decisions(cases,scores)
 assert post['retained']==sum(x['pick']>0 for x in rows)
 assert post['used'].get('actual',0)==sum(x['wins'][1]-x['AO'][0] for x in rows)
 return dict(views=diagnostics,post=post,anchored=decision(rows),choices=dict(choices),rollback=decision([x for x in rows if x['choice']=='O']),conditional=decision([x for x in rows if x['cover']]),exact=exact,discordant=[plus,minus],order='replica,oracle,independent,complementary,old_coverage,ref,pick',training_axes=ax,entry=dict(origins),first=dict(first),after=dict(end),local=totals(rows),timely=totals([r for r in rows if r['axis']==1]),intact=totals([r for r in rows if r['axis']==2]),groups=contrast([r['ng1']-r['ng0'] for r in rows]),retention=contrast([int(r['cover']>0)-int(r['base']>0) for r in rows]),details=rows)
def mixcheck(m):
 from audit525 import sha
 a=check('mix.seal');b=read('mix.open');end=check('mix.finish')
 assert a<=b['time']<end and b['seal']==sha('mix.seal')
 plan=raw('mix.plan');data=raw('mix.grade')
 split=raw("split.pkl");panel=[];mcount=0
 counts=Counter();steps=0;joint_roots=joint_tapes=joint_events=0
 for r,p,t in zip(m['mix'],plan,data,strict=True):
  assert p['r']==r
  steps+=verify_episode(p['o'],())
  if 'a' in p:steps+=verify_episode(p['v'],p['a'])
  if t is None:
   assert 'q' not in p
   continue
  q=p['q'];arr,num,mask=t;steps+=num
  exact=np.array([[o[1]==0 and 0<o[0]<3 and 0<o[j]<3 and o[j+1]==3 for j in range(2,16,2)] for o in arr])
  assert np.array_equal(mask,exact)
  joint_roots+=int(exact.any());joint_tapes+=int(exact.any(1).sum());joint_events+=int(exact.sum())
  assert p['o']['bit']==0 and p['v']['bit'] in (1,2) and p['o']['executed']!=p['v']['executed']
  assert q[:2]==[p['a'],()] and len(set(q))==16 and all(q[i+1]==p['a']+q[i] for i in range(2,16,2))
  assert arr.shape==(32,16) and np.isin(arr,[0,1,2,3]).all()
  y=(arr==3);d=y.astype(int)-y[:,:1].astype(int)
  assert np.array_equal(d,(~y[:,:1]&y).astype(int)-(y[:,:1]&~y).astype(int))
  assert np.allclose(p['x'][2:,82],-np.repeat(np.arange(7,0,-1)/7,2))
  counts[str(p['v']['bit'])]+=1
  assert split['roots'][mcount]==r
  last=arr[16:];success=(last==3).sum(0)
  assert np.array_equal(split['relative'][mcount],(success-success[0])/16)
  group=[]
  for i,j in enumerate(range(3,16,2)):
   probes=exact[:16,i].sum();rep=exact[16:,i].sum()
   gain=int(success[j]-success[0])
   pos=bool(probes and gain>0)
   plus=sum(u[0]!=3 and u[j]==3 for u in last)
   minus=sum(u[0]==3 and u[j]!=3 for u in last)
   assert plus-minus==gain
   for name,val in [('disc',bool(probes)),('repeat',bool(rep)),('positive',pos),('rescue',plus),('harm',minus)]:
    assert split[name][mcount,i]==val
   axis=p['v']['bit']
   drop=sum((u[0]&axis)>0 and not (u[j]&axis) for u in last)
   group.append([probes,rep,gain,plus,minus,drop,int(pos)*int((success[1:]<success[j]).sum())])
  panel.append(group);mcount+=1
 assert len(split['roots'])==mcount
 X=np.array(panel);D=X[:,:,0]>0;R=X[:,:,1]>0;G=X[:,:,2]
 stats={}
 for key,b in [('all',D|~D),('discovery',D),('positive',D&(G>0)),('neutral',D&(G==0)),('negative',D&(G<0)),('repeat',D&R),('repeat_positive',D&R&(G>0)),('only_confirmation',~D&R)]:
  stats[key]=dict(roots=int(b.any(1).sum()),slots=int(b.sum()),counts=X[b].sum(0))
 return dict(split=stats,roots=len(plan),by_axis=dict(counts),steps=steps,joint_roots=joint_roots,joint_tapes=joint_tapes,joint_events=joint_events)

def chainstats(m,tag='T'):
 c=covers(m,tag)
 rows=c['details'];a=c['anchored']
 c['summary']=dict(wins=sum(x['swins'] for x in rows),difference=contrast([(x['wins'][1]-x['swins'])/32 for x in rows]),
  strict=sum(x['summary']>0 for x in rows),first_in_pool=sum(x['firsthit']>0 for x in rows))
 from scipy.stats import binomtest
 for name in ['ordinary','accessible','topstrong','reverse','ref','summary']:
  pos=sum(x['pick']>0 and not x[name] for x in rows)
  neg=sum(x[name]>0 and not x['pick'] for x in rows)
  def counter(x):
   if name=='ref':return x['wins'][0]
   if name=='summary':return x['swins']
   return x[name+'Y']
  c[name+'_pair']=dict(wins=sum(counter(x) for x in rows),roots=sum(x[name]>0 for x in rows),tapes=sum(x[name] for x in rows),
   discordant=[pos,neg],p=binomtest(pos,pos+neg,.5,alternative='greater').pvalue if pos+neg else 1.,
   effect=contrast([(x['wins'][1]-counter(x))/32 for x in rows]))
 c['strongpool']=sum(x['strongpool']>0 for x in rows)
 alt=c['ordinary_pair'];n=c['local']['roots'][-1]
 hit=c['post']['uncalibrated_strict'][0];opp=c['local']['roots'][3]
 assert n<=hit<=opp
 c['nomination']=dict(eligible=opp,nominated=hit,used=n,improved=hit*26>10*opp)
 from verifyEnd import endcheck
 e=c['end2end']=endcheck(tag,c,select7)
 gates=dict(strict_roots=n>=3,external=all(e['pair'][k]['net']>0 for k in 'sd'),
  beats_A=a.get('change',{}).get('lo',0)>0,beats_summary=c['summary']['difference'].get('lo',0)>0)
 return c,gates
def verify(m,tag='T'):
 from verifyA import compare
 hashes={};train={}
 flows=raw(tag+'.plan');path=[]
 for r,arms in zip(m['value_test'],flows,strict=True):
  assert [z['name'] for z in arms]==['r','s']
  vals=[]
  for a in arms:
   n,loss,steps,paid=budget(a)
   assert not steps and not paid and a['r']==r and a['ab']=='full'
   vals.append(loss)
  path.append(vals)
 def tally(x):
  x=np.asarray(x)
  return dict(total=x.sum((0,2)),early=x[:,:,:2].sum((0,2)),blocks=x.sum(0),
     effect=ci((x[:,1]-x[:,0]).sum(1)),steps_per_arm=len(x)*672)
 flow=dict(all=tally(path),low=tally(path[::2]),high=tally(path[1::2]))
 p=raw(tag+'.transfer');y=raw(tag+'.grade')
 assert [x['r'] for x in p]==m['transferT']
 g=[compare(x,w) for x,w in zip(p,y,strict=True)]
 transfer={}
 for k in ['Pre','Summary','Mismatch','StrongFull','Internal']:
  pool=[i['scores'] for i in g if k in i['scores']]
  transfer[k]=dict(relative=ci([x[k]['relative']-x['Full']['relative'] for x in pool]),wins=[sum(x[j]['top'] for x in pool) for j in ('Full',k)])
 c,gates=chainstats(m,tag)
 from verifyCross import inspect_summary,check_summary


 d=inspect_summary(p,g)
 gates.update(summary_read=d['external']['lo']>.1 and d['changed']>0,summary_relative=d['relative']['lo']>0,internal_read=d['internal']['lo']>.05 and d['internal_changed']>0)
 targets=('Pre','Summary','Mismatch','StrongFull')
 for k in targets:
  obs=[(h,v) for h,v in zip(p,y,strict=True) if k in h['pred']]
  gains=[];pair=[];change=[]
  for h,v in obs:
   a,b=[h['pred'][w][h['f'],2] for w in ('Full',k)]
   j,l=int(a.argmax()),int(b.argmax())
   realized=v[0][:,h['f'],2].astype(float)
   delta=realized[:,j]-realized[:,l];gains.append(delta.mean())
   if j!=l:
    pa=a[j]-a[l];pb=b[l]-b[j]
    pair.append(np.mean((pb+delta)**2-(pa-delta)**2))
    change.append([pa,pb,delta.mean()])
  transfer[k].update(first=ci(gains),contest=contrast(pair),contested_sums=np.sum(change,axis=0)*24)
 def difference(w,pre):
  return np.array([r['scores'][w]['top']-r['scores'][pre]['top'] for r in g])
 pre=difference('Pre','SummaryPre');after=difference('Full','Summary')
 did=difference('Full','Pre')-difference('Summary','SummaryPre')
 assert np.array_equal(after,pre+did)
 d.update(pre_gap=ci(pre/24),did=ci(did/24),pre_total=pre.sum(),did_total=did.sum())
 gates.update(relative=all(transfer[k]['relative']['lo']>0 for k in targets),choice=all(transfer[k]['wins'][0]>transfer[k]['wins'][1] for k in ('Pre','Summary','StrongFull')),strong=flow['all']['effect']['lo']>0)
 return dict(hashes=hashes,train=train,coverage=c,summary_check=d,flow=flow,transfer=transfer,public_pairs=public_pairs(p,y),gates=gates)

def public_pairs(plans,grades):
 out={}
 for group in ['Pre','Summary','top2']:
  rows=[]
  for p,g in zip(plans,grades,strict=True):
   f=p['f']
   a=p['pred']['Full'][f,2].astype(float)
   i=int(a.argmax())
   j=int(np.argsort(-a,kind='stable')[1]) if group=='top2' else int(p['pred'][group][f,2].argmax())
   if i==j:continue
   y=g[0][:,f,2].astype(float)
   v=y[:,i]-y[:,j]
   row={'net':v.mean(),'margin':a[i]-a[j]}
   for key in ['Internal','Summary','Pre']:
    u=p['pred'][key][f,2].astype(float)
    b=u[i]-u[j];d=row['margin']-b
    gain=2*d*(v-b).mean()-d*d
    assert np.isclose(gain,((v-b)**2-(v-b-d)**2).mean())
    row.update({key+'_'+k:z for k,z in dict(D=d,alignment=2*d*(v-b).mean(),cost=d*d,gain=gain).items()})
   rows.append(row)
  out[group]=dict(n=len(rows),stats={k:ci([r[k] for r in rows]) for k in rows[0]} if len(rows)>1 else {})
 return out
