"""Independent file-only calculator: no agent, simulator, trainer or driver imports."""
from pathlib import Path
import sys,json,hashlib,math
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def digest(obj):return hashlib.sha256(json.dumps(obj,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def manifest(f):
 for p,h in read(f)['files'].items():assert sha(p)==h,p
def checkroots(xs,start,n):
 assert [x['root'] for x in xs]==list(range(start*10**12,start*10**12+n))
def local(old,ev,new):
 return [m for j,m in enumerate((2,1)) if old==0 and ev[j]!=3 and new==m]
def chain(x):
 if not x:return False
 o,p,q,z=x['bits'];h=x['hits'];hit=bool(local(o,x['events'][0],p) and q!=3 and z==3 and all(h) and h[1][0]<h[0][0])
 assert hit==x['hit'];return hit
def gate():
 manifest('stage0_lock.json');w=read('wiring.json');c=read('census.json');z=read('probe.json');checkroots(w,1810,4);checkroots(c,1830,96);checkroots(z,1840,96)
 wiring=sum(bool(a['native'] and a['closed'] and all(a['hits']) and a['sealed'] and len(set(a['pre']))==1) for a in w)
 ds=[a['witness'] for a in c if a['witness']];found=sum(chain(a['source']) for a in ds);fresh=sum(any([chain(x) for x in a['new']]) for a in ds)
 changed=pr=pc=pa=0;diffseal=0;nonempty=0;receipt_changes=0
 for group in z:
  partial=ch=False;h=digest(group['pre']);nonempty+=bool(group['pre']['first']['pg'])
  assert len(group['rows'])==4
  for i,row in enumerate(group['rows']):
   assert row['pre']==h and row['k']==i
   o=row['old'];b=row['tested'];f=local(o['bit'],o['event'],b['bit']);assert row['repair']==f
   arms=row['second'];different=arms['true']['pg']!=arms['shuffle']['pg'];changed+=different;diffseal+=arms['true']['pg']!=arms['sealed']['pg'];pa+=bool(f);partial|=bool(f);ch|=bool(f and different)
   other=group['rows'][(i+1)%4];receipt_changes+= (o,b)!=(other['old'],other['tested'])
  pr+=partial;pc+=ch
 gates=dict(wiring=wiring==4,discovery=found>=8,fresh=fresh>=4,proposal_shift=changed/384>=.1,partial_roots=pr>=8,partial_shift_roots=pc>=4)
 return dict(pass_gates=gates,**{'pass':all(gates.values())},wiring=wiring,census_roots=96,base_bits=np.bincount([a['base'] for a in c],minlength=4).tolist(),local_roots=sum(a['local'] for a in c),singles=sum(a['single_n'] for a in c),pairs=sum(a['pairs_n'] for a in c),found=found,fresh=fresh,fresh_hit_tapes=sum(sum(chain(x) for x in a['new']) for a in ds),probe_roots=96,first_nonempty_roots=nonempty,trials=384,true_shuffle_changed=changed,true_sealed_changed=diffseal,receipt_summary_changed=receipt_changes,partial_trials=pa,partial_roots=pr,partial_shift_roots=pc)
def ci(rows,k):
 a=np.asarray(rows,float);x,y=a.T;n=len(x)
 if sum(y)==0 or sum(y>0)<2:return dict(point=None,lower=None,den=int(sum(y)),pass_gate=False)
 v=sum(x)/sum(y);se=(x-v*y).std(ddof=1)/math.sqrt(n)/y.mean();l=v-t.ppf(1-.05/k,n-1)*se
 return dict(point=float(v),lower=float(l),den=int(sum(y)),pass_gate=bool(l>0))
def grade():
 manifest('lock.json');manifest('seal.json');assert read('open.json')['seal']==sha('seal.json');f=read('train_training.json')['frequency']
 m=read('mech_commit.json');g=read('mech_grade.json');checkroots(m,1860,192);checkroots(g,1860,192)
 metrics={s:[] for s in ('intact_brier','timely_brier','joint_brier','chain_seal','chain_shuffle','withdraw','withdraw_gain')}
 for x,y in zip(m,g):
  fr=x['forks'];pred=fr['pre']['first']['pred'];scores=[0.,0.,0.];ct=0;diff=[0,0]
  for row,arm in zip(fr['rows'],y['chain']):
   obs=row['tested']['event']
   for j,k in enumerate((4,4,2)):
    a=np.asarray(pred[4*j:4*j+4]) if j<2 else pred[-1];b=np.array(f[j][:k]) if j<2 else f[j][1];target=np.eye(k)[obs[j]] if j<2 else obs[j]
    scores[j]+=float(np.sum((b-target)**2)-np.sum((a-target)**2))
   if local(row['old']['bit'],row['old']['event'],row['tested']['bit']):
    ct+=1
    for i,mode in enumerate(('sealed','shuffle')):diff[i]+=int(chain(arm['true']))-int(chain(arm[mode]))
  for name,val in zip(list(metrics)[:5],[(s,4) for s in scores]+[(d,ct) for d in diff]):metrics[name].append(val)
  wr=[bool(o['held'] and o['pg']!=o['held'] and o['trial_bits']==[3,o['trial_bits'][1]] and o['trial_bits'][1]!=3) for o in x['transfer']]
  metrics['withdraw'].append((int(wr[1])-int(wr[0]),1))
  d=np.mean([int(q==3)-int(p==3) for p,q in y['transfer'][1]])
  metrics['withdraw_gain'].append((d*wr[1],int(wr[1])))
 c=read('speed_commit.json');g=read('speed_grade.json');checkroots(c,1870,96);checkroots(g,1870,96);sp={k:[] for k in ('steps','early_failures','recurrence')};att=[0,0]
 for x,y in zip(c,g):
  results=[];assert x['arms'][0]['events']==x['arms'][1]['events']
  for h,(a,b) in enumerate(zip(x['arms'],y['arms'])):
   assert all(z['steps']==112 for z in a['blocks'])
   ok=[sum(v['bit']==3 for v in block)>=8 for block in b];cp=next((j+1 for j in range(2,8) if all(ok[j-2:j+1])),None);att[h]+=int(cp is not None)
   relevant=[v['tested'][j]!=3 for block in b[4:] for v in block for j,mask in enumerate((2,1)) if mask in a['events'] and v['original'][j]!=3]
   results.append([112*(cp or 8),sum(i!=3 for z in a['blocks'][:2] for i in z['bits']),sum(relevant),len(relevant)])
  a,b=results;assert a[-1]==b[-1]
  for k,v in zip(sp,[(b[0]-a[0],1),(b[1]-a[1],1),(b[2]-a[2],a[-1])]):sp[k].append(v)
 return dict(mechanism={k:ci(v,7) for k,v in metrics.items()},speed={k:ci(v,3) for k,v in sp.items()},attained_rfl_ordinary=att)
def calculate():
 g=gate();f=['stage0_lock.json','wiring.json','short_training.json','census.json','probe.json','short_rfl.pt','short_ordinary.pt']
 o=dict(stage0=g,training=read('short_training.json'),decision='STOP_STAGE_0' if not g['pass'] else 'READY_FOR_TIMED_TRAINING')
 if (D/'open.json').exists():
  assert g['pass'];o.update(formal=grade(),decision='FORMAL_COMPLETE');f+=['lock.json','seal.json','open.json','mech_grade.json','speed_grade.json']
 elif not g['pass']:assert not any((D/k).exists() for k in ('lock.json','mid_rfl.pt','open.json','mech_commit.json','speed_commit.json'))
 o['audited_hashes']={k:sha(k) for k in f};return o
if __name__=='__main__':
 o=calculate()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as f:json.dump(o,f,indent=2,ensure_ascii=False)
 if (D/'RESULTS.json').exists():assert read('RESULTS.json')==o
 print(json.dumps(o,ensure_ascii=True))

