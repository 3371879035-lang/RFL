"""Descriptive decompositions only; never used to choose a method or gate."""
from audit535 import *
from collections import Counter
def analyze(folder):
 out=Path(folder); log={}; table={}; total=Counter()
 def add(k,v):table.setdefault(k,[]).append(float(v))
 def pairs(j):return zip(gz(out/f'commit{j}.gz'),gz(out/('grade2.resume.gz' if j==2 and folder=='dev' else f'grade{j}.gz')),strict=True)
 # Paired menu score differences and post-capture examples
 examples={};ranks=[]
 for a,b in pairs(0):
  if 'a' not in a:continue
  p=a['a'];o=a['o'];q=a['q'];r=a['r'];av=b['a'];qv=b['q']
  total['a_fired']+=int(p[5][0]>=0);total['has_A']+=1
  partial=not o[2][2] and not p[2][2] and (p[1]>o[1] or any(p[2][i]>o[2][i] for i in (0,1)))
  grp='escape' if p[2][2] else 'partial' if partial else 'other'
  act='hold' if q==p[0] else 'rollback' if q==o[0] else 'append'
  harm=sum(t[2]>u[2] for t,u in zip(av,qv));save=sum(t[2]<u[2] for t,u in zip(av,qv))
  total[grp+'_'+act+'_harm']+=harm;total[grp+'_'+act+'_save']+=save
  add(grp+'_'+act,save-harm)
  if harm!=save:
   k=grp+'_'+('gain' if save>harm else 'loss')
   if k not in examples or abs(examples[k]['net'])<abs(save-harm):
    examples[k]=dict(root=r,O=o,A=p,Q=q,operation=act,save=save,harm=harm,net=save-harm)
  if 'p' not in a:continue
  pred=a['p'];y=np.array(b['Y']);yy=y.mean(1);v=np.array(pred['full']);f=v.argmax()
  for k in ('pre','summary','strong','mismatch','repeat'):
   if k not in pred:continue
   x=np.array(pred[k]);u=x.argmax()
   jump=v-x;jump-=jump.mean()
   cost=(jump**2).mean();align=2*(jump*(yy-x)).mean()
   assert abs(align-cost-(np.var(yy-x)-np.var(yy-v)))<1e-9
   add(k+'_align',align);add(k+'_cost',cost);add(k+'_benefit',align-cost)
   if u!=f:
    add(k+'_pred_gap',v[f]-v[u]);add(k+'_observed',yy[f]-yy[u])
    total[k+'_top_saved']+=int(sum(y[f]>y[u]));total[k+'_top_lost']+=int(sum(y[f]<y[u]))
  ranks.append([int(r),len(v),np.ptp(yy),np.ptp(v)])
 log['examples']=examples;log['menu_n']=len(ranks)
 for r,n,y,p in ranks:
  add('menu_count',n);add('true_range',y);add('pred_range',p)
 for a,b in pairs(1):
  for j,((q,u),(z,v)) in enumerate(zip(a['keep'],a['clear'])):
   add('encounter'+str(j+1),loss(v)-loss(u))
   total['keep_clear_different']+=int(q!=z)
  change=a['changed'];stable=a['stable']
  for k,t in (('switch',change),('stable',stable)):
   total[k+'_fired']+=int(any(i>=0 for i in t[1][5]))
   total[k+'_escape']+=t[1][2][2]
   total[k+'_withdraw']+=int(t[0]!=a['old'])
  if all(sum(x)>=4 and sum(y)<=2 for x,y in b['evidence']):
   key='expired_'+str(stable[0]!=a['old'])+'_'+str(change[0]!=a['old'])
   total[key]+=1
 for i,(a,b) in enumerate(pairs(2)):
  for k in 'rsdmc':
   for j,(p,h) in enumerate(a[k]):
    typ='first' if j==0 else 'continuation' if a['shifts'][j]==a['shifts'][j-1] else 'switch'
    total[k+'_'+typ+'_blocks']+=1;total[k+'_'+typ+'_esc']+=sum(b[k][j])
    for t in h:
     if t[2]==None:continue
     total[k+'_completed']+=1
     total[k+'_escaped']+=t[2][2];total[k+'_loop']+=1-t[2][0];total[k+'_near']+=1-t[2][1]
     total[k+'_edits']+=int(t[0][6]>=0);total[k+'_two_sites']+=int(t[0][9]>=0)
     total[k+'_edit_triggered']+=int(max(t[5])>=0);total[k+'_offered']+=len(t[-1])
  for k in 'sdmc':
   z=stats(a,b,k);x=stats(a,b,'r')
   for key in ('fail','repeat','early','esc','time'):
    add(k+'_'+('high' if i//2%2 else 'low')+'_'+key,(z[key]-x[key])*(-1 if key=='esc' else 1))
 for path in sorted(out.glob('practice*.jsonl')):
  with path.open() as f:
   for line in f:
    r,k,blocks=json.loads(line)
    for h in blocks:
     total[k+'_train_block']+=1;total[k+'_train_deploy_steps']+=sum(l[1] for l in h[2])
     if len(h)>3:total[k+'_train_labeled_candidates']+=len(h[3])
 log['counts']=total
 log['paired']={k:ci(v) for k,v in table.items()}
 return log
if __name__=='__main__':
 v={k:analyze(k) for k in ('dev','formal') if Path(k).is_dir()}
 with open('diagnosis.json','x') as f:json.dump(v,f,indent=2)
