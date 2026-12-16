"""Independent chain audit: raw tapes only; no learner/plant."""
from audit527 import *
from verifyA import verify_episode
from calibrate import compute
def sealed(tag):
 ts=check(tag+'.seal')
 op=read(tag+'.open')
 assert ts<=op['time']<check(tag+'.finish') and op['seal']==sha(tag+'.seal')
 return raw(tag+'.plan'),raw(tag+'.grade')
def checkchain():
 check('compare.lock')
 R=read('roots.json')
 refs=sum(R.values(),[])
 for k in ('rep1','rep2','rep3'):
  refs+=read(k+'/roots.json')['marginal']
 assert len(refs)==len(set(refs)) and min(refs)>13981000000000007
 for phase in ['post','trial']:
  assert [g['r'] for g in raw(phase+'.history')]==R[phase]
 w=compute(*sealed('post'))
 coeff,rep=compute(*sealed('trial'),w)
 assert read('selection.json')==rep
 assert all(np.allclose(v,np.load('post.npz')[k]) for k,v in coeff.items())
 plans,labels=sealed('chain')
 assert [h['r'] for h in plans]==R['chain'] and len(plans)==2048
 rows=[]
 for h,g in zip(plans,labels,strict=True):
  verify_episode(h['o'],())
  if h['o']['bit']!=0:
   assert not g
   continue
  assert [t for t,_ in g]==list(range(701,733))
  p=h['chains'];assert p['r']['a']==p['off']['a'] and p['r']['menu']==p['off']['menu']
  row={'root':h['r']}
  for k,v in p.items():
   a=v['a'];f=v['final'];ob=v['v'];part=ob['bit'] in (1,2) and ob['executed']!=h['o']['executed']
   assert part==v['partial']
   verify_episode(ob,a)
   if not k.startswith('nom'):
    assert h['opts'][np.argmax(v['first'])]==a
    if part:
     sel=v['sel'];x=sel['features'];o,ab=x[13:15];b=1-o-ab
     assert x[12]==(ob['bit']==1)
     if coeff[k].shape[1]==26:x=np.r_[x,b,ab*x[2:4],b*x[2:4],o*x[2:4]]
     assert np.isclose((coeff[k]@np.r_[1,x]).mean(),sel['delta'])
     assert v['menu'][sel['j'] if sel['delta']>0 else 0]==f
    else:
     val=np.where(v['out'][:,2]>=v['out'][0,2],v['out'][:,9],-np.inf);val[0]=0
     assert v['menu'][val.argmax()]==f
   wins=[];hits=[]
   for t,cache in g:
    tr=[cache[q] for q in ((),a,f[1:],f)]
    O,A,B,F=[x['bit'] for x in tr]
    wins.append([A==3,F==3,A!=3 and F==3,A==3 and F!=3])
    if part and len(f)==2 and f[:1]==a and O==0 and A in (1,2) and B in (1,2) and F==3 and all(any(x!=y for x,y in zip(tr[i]['executed'],tr[j]['executed'])) for i,j in [(0,1),(0,2),(1,3),(2,3)]):hits.append(t)
   ay,fy,res,harm=map(int,np.sum(wins,0))
   assert fy-ay==res-harm
   row[k]=dict(part=part,A=ay,F=fy,rescue=res,harm=harm,hit=hits,changed=a!=f)
  if not row['r']['part']:assert row['r']==row['off']
  rows.append(row)
 def panel(data):
  def arr(k,v):return np.array([d[k][v] for d in data])
  out={}
  for k in ['r','off','s','d','nom_r','nom_off']:
   d={v:int(arr(k,v).sum()) for v in ['A','F','rescue','harm','changed']}
   d.update(hold=ci((arr(k,'F')-arr(k,'A'))/32),strict=sum(bool(t[k]['hit']) for t in data),tapes=sum(len(t[k]['hit']) for t in data))
   for ctrl in ['s','d','off']:
    diff=arr(k,'F')-arr(ctrl,'F')
    d[ctrl]=dict(effect=ci(diff/32),net=int(diff.sum()))
   out[k]=d
  return dict(n=len(data),arms=out)
 local=panel([x for x in rows if x['r']['part']]);allcases=panel(rows)
 a=local['arms']['r'];b=local['arms']['off'];c=allcases['arms']['r']
 gates=dict(more=a['rescue']>b['rescue'],no_extra_harm=a['harm']<=b['harm'],net_improved=c['off']['net']>0,hold=a['hold']['mean']>0,chain_d=c['d']['net']>0,witness=c['strict']>=3)
 return dict(local=local,entry=allcases,gates=gates,calibration=rep,details=rows)
if __name__=='__main__':
 z=checkchain()
 save('chains.json',z)
 print(z['gates'],sha('chains.json'))