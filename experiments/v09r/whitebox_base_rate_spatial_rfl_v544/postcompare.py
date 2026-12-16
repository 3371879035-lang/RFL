from history_lock import *
import numpy as np
v=json.load(open('postgradient.json'))
scores={}
for rep in range(3):
 f=here/'dev';D=np.load(f/f'{rep}r2.data.npz');h=D['h'];x=D['x'];m=D['mask']
 def features(arm):
  w=np.load(f/f'{rep}{arm}2.npz')
  def proj(a,k):return np.tanh(a@w[k+'.weight'].T+w[k+'.bias'])
  t=proj(h,'t');q=proj(x,'q')
  a=np.exp((q[:,:,None,:]*t).sum(-1)/8)*m
  b=(a[...,None]*t).sum(-2)/np.maximum(a.sum(-1,keepdims=True),1e-10)
  z=proj(np.concatenate((q,b,q*b),-1),'z')[m[:,:,0]].astype(float)
  return z-z.mean(0)
 u=features('r')
 for arm in 'xsd':
  b=features(arm)
  scores[str(rep)+arm]=np.linalg.norm(u.T@b)**2/(np.linalg.norm(u.T@u)*np.linalg.norm(b.T@b))
print('linear CKA common R full input',scores)
for arm in 'rsdx':
 keys=[str(j)+arm for j in range(3)]
 print(arm,'z spectral',np.mean([v['spectra'][k]['z.weight']['sv'][0] for k in keys]),'basic,aux,aux/basic cos,relative/basic cos,adv/basic cos,history grad',*[round(np.mean([v['gradient'][k].get(n,0) for k in keys]),5) for n in ['basic','low_or_aux','low_or_aux_basic','relative_basic','adv_basic','token_col']])
print('r output norm',np.mean([v['spectra'][str(j)+'r']['o.weight']['rows'] for j in range(3)],0))
