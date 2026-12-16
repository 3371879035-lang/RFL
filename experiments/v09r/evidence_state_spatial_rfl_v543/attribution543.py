"""Post-stop: no environment replay, no new scoring or tuning."""
from audit543 import *
def report(path):
 split={}; menu={}
 cal=np.load(Path(path)/'calr.npz')
 Y=cal['rows'];P=cal['pred']
 keep=(Y[:,23]==0)&(Y[:,1]==1)&(Y[:,25]==1)
 for name,mask in (('selection',Y[:,0]%5==0),('remaining_OOF',Y[:,0]%5!=0)):
  idx=keep&mask
  net=Y[idx,7];vals=P[idx];deltas=net*((vals[:,2]>0).astype(int)-(vals[:,0]>0).astype(int))
  split[name]=dict(n=int(idx.sum()),gains=(net[:,None]*(vals>0)).sum(0).tolist(),typed_minus_raw=ci(deltas/12),
    switched=int(np.sum((vals[:,2]>0)!=(vals[:,0]>0))),nonzero=int(np.sum(deltas!=0)))
 ledger=[]
 for a,b in zip(gz(Path(path)/'commit0.gz'),gz(Path(path)/'grade0.gz'),strict=True):
  ch=a.get('challenge')
  if not ch or ch['key']!='local1':continue
  i=ch['j'];y0=np.asarray(b['a'])[:,2];y1=np.asarray(b['challenge']);change=y1-y0
  d,c,u=a['triplet'][i]
  item=dict(root=a['r'],raw=ch['scores']['raw'],typed=ch['scores']['typed'],natural=ch['scores']['natural'],n=int(change.sum()),op=ch['op'],
   rescued=int((change>0).sum()),broken=int((change<0).sum()),expected_rescue=24*d*c*u,expected_break=24*d*c*(1-u),kept=int(y0.sum()),new=int(y1.sum()))
  assert abs(item['raw']-d*c*(2*u-1))<1e-6
  ledger.append(item)
 def aggregate(lst):
  return dict(n=len(lst),roots_nonzero=sum(v['n']!=0 for v in lst),net=sum(v['n'] for v in lst),
   **{k:sum(v[k] for v in lst) for k in ('rescued','broken','expected_rescue','expected_break','kept','new')})
 for i in [0,1]:
  for j in [0,1]:
   menu['raw%d_typed%d'%(i,j)]=aggregate([v for v in ledger if (v['raw']>0)==i and (v['typed']>0)==j])
 raw=[v for v in ledger if v['raw']>0];top=sorted(raw,key=lambda v:v['raw'])[-(len(raw)//4):]
 menu['raw_selected']=aggregate(raw);menu['raw_selected_Q4']=aggregate(top)
 menu['typed_selected']=aggregate([v for v in ledger if v['typed']>0])
 margin=np.array([v['n']*((v['typed']>0)-(v['raw']>0)) for v in ledger])
 return dict(split=split,menu=menu,typed_effect=ci(margin/24),q4=top,all=ledger)
with open('attribution.json','x') as f:json.dump({p:report(p) for p in ('dev','formal') if Path(p).exists()},f,indent=1)
