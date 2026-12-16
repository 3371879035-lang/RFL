"""Only open sealed challenge decisions and the corresponding same-tape grades."""
from audit545 import *
from collections import Counter
def part(z):
 def total(k):return sum(v[k] for v in z)
 return dict(n=len(z),pred=total('pred'),actual=total('actual'),rescue=total('rescue'),harm=total('harm'),
             ci=ci([v['actual']/24 for v in z]),deployed=total('gain'))
def analyze(path):
 result={};ledger=[];sel=read(path/'calibration.json')
 for a,b in zip(gz(path/'commit0.gz'),gz(path/'grade0.gz'),strict=True):
  if 'challenge' not in a:continue
  ch=a['challenge'];j=ch['j'];k=ch['key']
  assert ch['winner']==sel['r']['winner'][k]
  d=np.asarray(b['challenge'])-np.array(b['a'])[:,2]
  use=a['q']!=a['a'][0]
  assert use==(ch['profit']>0)
  ledger.append(dict(root=a['r'],op=('rollback','samebase','newbase')[ch['op']],key=k,accepted=use,method=ch['winner'],
      scores=ch['scores'],pred=24*ch['profit'],actual=int(d.sum()),rescue=int((d>0).sum()),harm=int((d<0).sum()),gain=int(d.sum())*use))
 for key in ('local1','first1'):
  subset=[v for v in ledger if v['key']==key]
  stats={}
  for score in ['raw','natural','typed','locked']:
   z=[dict(v,pred=24*v['scores'][score],gain=v['actual']*(v['scores'][score]>0),accepted=v['scores'][score]>0) if score!='locked' else v for v in subset]
   group={}
   for ix,item in enumerate((z,[v for v in z if v['accepted']],[v for v in z if not v['accepted']])):
    unit=('all','accepted','rejected')[ix]
    group[unit]=part(item)
    for op in ('rollback','samebase','newbase'):
     group[unit+'_'+op]=part([v for v in item if v['op']==op])
    for label,par in (('familiar',1),('held',0)):
     group[unit+'_'+label]=part([v for v in item if v['root']%2==par])
    for i,bin1 in enumerate(np.array_split(sorted(item,key=lambda v:v['pred']),4),1):
     group[unit+'_Q'+str(i)]=part(bin1.tolist())
   for i,bin1 in enumerate(np.array_split(sorted(z,key=lambda v:v['pred']),4),1):
    for accept in (True,False):
     group['all_Q'+str(i)+('_yes' if accept else '_no')]=part([v for v in bin1 if v['accepted']==accept])
   group['change_vs_locked']=ci([(a['gain']-b['gain'])/24 for a,b in zip(z,subset)])
   stats[score]=group
  result[key]=stats
 cal={}
 for arm in 'rsdx':
  with np.load(path/f'cal{arm}.npz') as f:
   y=f['rows'];p=f['pred']
   mask=(y[:,1]==1)&(y[:,25]==1)&(y[:,23]==0)
   cal[arm]=dict(usable=int(y[1::2,25].sum()),roots=len(y)//2,local=int(mask.sum()),local_oof=int((mask&(y[:,0]%5!=4)).sum()),local_reserved=int((mask&(y[:,0]%5==4)).sum()),
     operations=np.bincount(y[mask,24].astype(int),minlength=3).tolist(),winner=sel[arm]['winner'])
 return dict(summary=result,ledger=ledger,cal=cal)
def main():
 allstats={};text=[]
 def line(s=''):text.append(s)
 line('# 同菜单提名与采纳复核')
 line('每个挑战者先封存再与 A 同带评分。预计、实测均折算成逃脱次数，破坏为正计数。拒绝行列的是若执行的结果，不加到实际策略收益。Q1 至 Q4 在各自集合内按预测升序分组，不混用分母。三法反事实固定提名与首改，非重训策略。')
 for path in (Path('dev'),Path('formal')):
  if not path.is_dir():continue
  data=analyze(path);allstats[str(path)]=data
  group=data['summary']['local1']
  line('## '+str(path)+' 同块实修')
  line('|估计|集合|根|预计|救回|破坏|实测净增|');line('|---|---|---|---|---|---|---|')
  for score,g in group.items():
   for label,row in g.items():
    if label=='change_vs_locked' or (score!='locked' and label not in ('accepted','rejected','accepted_Q4')):continue
    line('|%s|%s|%d|%.3f|%d|%d|%d|'%(score,label,row['n'],row['pred'],row['rescue'],row['harm'],row['actual']))
  line()
  for arm,v in data['cal'].items():line('- '+arm+' 校准：'+str(v))
 with open('evidence.json','x') as f:json.dump(allstats,f,indent=1,allow_nan=False)
 Path('EVIDENCE.md').open('x',encoding='utf8').write('\n'.join(text)+'\n')
if __name__=='__main__':main()
