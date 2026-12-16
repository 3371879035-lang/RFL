"""Only archived logs. No simulator or policy imports."""
from audit527 import *
from verifyC import memory
from verifyB import metrics
from power527 import continuous
from collections import Counter
def checkmemory():
 check('memory.lock');s=check('memory.seal');op=read('memory.open')
 assert s<=op['time']<check('memory.finish') and op['seal']==sha('memory.seal')
 R=read('roots.json')
 p=raw('memory.plan');y=raw('memory.grade')
 assert [a['r'] for a in p]==R['memory'] and len(p)==len(y)==512
 reports={};dif={}
 for k in ['fifo','adapt']:
  pairs=[]
  for d,g in zip(p,y):
   assert all(a['log'][0]==b['log'][0] for a,b in zip(d[k],d['clear']))
   assert d[k+'_fork']['log'][0]==d['fifo_fork']['log'][0]
   pairs.append((dict(**{a:d[a] for a in ('r','z','alt','src','old')},paths=[d[k],d['clear']],fork=d[k+'_fork']),g[k]))
  v=memory(pairs);rows=v.pop('details');L=np.array([d['L'][1]['loss']-d['L'][0]['loss'] for d in rows])
  assert v['effect']['loss']['mean']==L.mean()
  v.update(power=continuous(ci(L),512,'memory','memory'),net=L.sum(),wtl=[int((np.sign(L)==j).sum()) for j in (1,0,-1)])
  reports[k]=v;dif[k]=L
 assert reports['fifo']['totals'][1]==reports['adapt']['totals'][1]
 assert reports['fifo']['expired']['n']==reports['adapt']['expired']['n']
 v=reports['adapt']
 gates=dict(stable_improved=v['net']>reports['fifo']['net'],minimum=v['net']>=.07*512,power=(v['power']['needed'] or 1e20)<=3500,withdraw=v['expired']['rate']['mean']>=.45,recovery=v['expired']['gain'][1]['mean']>=.10)
 del p,y,pairs
 p=raw('stream.plan');y=raw('stream.grade')
 labels=['fifo','adapt','clear','strong','strong_adapt','masked','single']
 assert [u[0]['r'] for u in p]==R['stream'] and len(p)==len(y)==512
 logs=[];blocks=[]
 for cols,(grades,laws) in zip(p,y):
  assert grades.shape==(7,8,16) and len(cols)==7
  assert all([a['log'][0] for a in b['blocks']]==[a['log'][0] for a in cols[0]['blocks']] for b in cols)
  vals=[metrics(b,g) for b,g in zip(cols,grades)]
  assert not any(a['steps'] for a in vals)
  logs.append(vals)
  blocks.append((np.array([[b['loss'] for b in x['blocks']] for x in cols]),(grades==3).sum(2),[0]+[1+int(z!=prev) for prev,z in zip(laws,laws[1:])]))
 sums={name:{k:sum(d[i][k] for d in logs) for k in logs[0][0]} for i,name in enumerate(labels)}
 def compare(i,j):
  matrix=np.array([[(loss[j,ix]-loss[i,ix]).sum(),(win[i,ix]-win[j,ix]).sum(),ix.sum()] for loss,win,z in blocks for ix in [np.asarray(z)==a for a in range(3)]]).reshape(-1,3,3)
  res={}
  for a,label in enumerate(['initial','same','changed']):
   l,w,n=matrix[:,a].T;res[label]=dict(blocks=n.sum(),loss=l.sum(),win=w.sum(),interval=ci(l))
  assert matrix[:,:,0].sum()==sums[labels[j]]['failure']-sums[labels[i]]['failure']
  return res
 changes={labels[i]+'_vs_'+labels[j]:compare(i,j) for i,j in [(1,0),(1,2),(0,2),(4,3)]}
 c=changes['adapt_vs_fifo']
 gates.update(switch=c['changed']['loss']>0,extension=c['same']['loss']>=0)
 return dict(stable=reports,delta=ci(dif['adapt']-dif['fifo']),stream=sums,blocks=changes,gates=gates)
if __name__=='__main__':
 res=checkmemory();save('memory.json',res)
 print(res['gates'],sha('memory.json'))
