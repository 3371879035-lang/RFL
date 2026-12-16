"""Portable learned timing/dispatch/evidence component, conditional on a pair of observed source trajectories.
The donor search itself is in sequence399b.py. This module never reads an unseen recipient's terminal."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json,gzip,zipfile,pickle,io,argparse,numpy as np
from prepare399 import P,j,write
from sequence399b import feature,onehot,util,Driver,Regress
class SavedWorker(pickle.Unpickler):
 # The original Windows workers named these two local classes __mp_main__. Only for our trusted internal checkpoints.
 def find_class(self,mod,name):
  if mod=='__mp_main__' and name in ('Driver','Regress'):return {'Driver':Driver,'Regress':Regress}[name]
  return super().find_class(mod,name)
def export(pt,out):
 with zipfile.ZipFile(pt) as z:states=SavedWorker(io.BytesIO(z.read(next(m for m in z.namelist() if m.endswith('/data.pkl'))))).load()
 for k,s in states.items():
  vals={'dispatch':s['driver'].fitptr,'selected':np.array(s['selected'])}
  for name in ('time','before','after'):
   if s[name].st is not None:
    for f,arr in zip(('mean','scale','w'),s[name].st):vals[name+'_'+f]=arr
  with (out/(k+'.npz')).open('xb') as fl:np.savez_compressed(fl,**vals)
class Downstream:
 def __init__(self,path):
  with np.load(path,allow_pickle=False) as z:self.w=dict(z);self.selected=str(z['selected'])
 def reg(self,key,x):
  w=self.w;return float(((x-w[key+'_mean'])/w[key+'_scale'])@w[key+'_w']) if key+'_w' in w else 0.
 def dispatch(self,x,desired,original):
  p=np.einsum('d,adk->ak',x,self.w['dispatch']);a=max((v for v in range(4) if v!=original),key=lambda v:p[v,desired]);return a,float(p[a,desired])
 def propose(self,bad,good,g):
  # Tuple: (public frames [observable state, nominal, delivered], issued requests, executed actions).
  bt,bs,be=bad;gt,gs,ge=good;claims=[]
  for t in range(6,min(len(bt),len(gt))):
   if be[t]==ge[t]:continue
   b=bt[t][0]+[bt[t][1]];gg=gt[t][0]+[gt[t][1]];x=feature(b,bs[:t],be[:t],t);y=feature(gg,gs[:t],ge[:t],t)
   a,pr=self.dispatch(x,ge[t],b[9]);rev,pp=self.dispatch(y,be[t],gg[9]);key=np.r_[1.,x[1:],y[1:]-x[1:],onehot(ge[t]),onehot(be[t]),pr,pp,int(g==1),int(be[5]==ge[5]),int(t==6),int(be[t-1]!=ge[t-1])]
   claims.append(dict(t=t,forward=a,reverse=rev,desired=ge[t],initial=be[t],x=key,source_x=x,rank=self.reg('time',key)))
  return max(claims,key=lambda c:c['rank']) if claims else None
 def evidence(self,c,b,g,poor,better,forward,reverse):
  # (terminal actually observed, delivery actually observed). No credit just for submitting the desired command.
  fd=util(b,forward[0],g)-util(b,poor,g);rd=util(b,better,g)-util(b,reverse[0],g);return np.array([fd,rd,(fd+rd)/2,forward[1]==c['desired'],reverse[1]==c['initial'],forward[0]==better,reverse[0]==poor],float)
 def apply(self,c,poor_action,gap,actual_cross,public_now,submitted,executed):
  no=[poor_action,-1,-1]
  if c is None:return dict(before=no,after=no)
  t=c['t'];x=feature(public_now,submitted,executed,t) if public_now is not None else None
  key=np.r_[1.,c['x'][1:],x-c['source_x'] if x is not None else np.zeros_like(c['source_x']),float(x is not None),gap]
  a,pp=self.dispatch(x,c['desired'],public_now[9]) if x is not None else (-1,0.);pre=self.reg('before',key);e=actual_cross;res=np.r_[key,e,pp,e[0]*np.mean(abs(key[-len(c['source_x'])-2:-2]))];post=pre+e[0]+self.reg('after',res)
  proposed=[poor_action,t,a] if a>=0 else no;return dict(before=proposed if pre>0 else no,after=proposed if post>0 else no,predicted_before=pre,predicted_after=post)
def check(args):
 i,r,C=args;home=r/str(i);out=home/'downstream_parameters';out.mkdir();export(home/'continuation.pt',out);cnt=Counter();peak=0.
 for k in ('U','T'):
  m=Downstream(out/(k+'.npz'))
  for pan in range(C['blind_waves']):
   d=home/f'{pan:03}_blind';get=lambda name:j(d/(k+'_'+name+'.json'));ss=get('source_experiments');hy=get('hypotheses_before_cross');actual=get('cross_facts');ca=get('committed_before_target_outcome');po=get('pool');D=set(po['source']);raw={};pr={}
   with gzip.open(d/'actual.jsonl.gz','rt',encoding='utf8') as fl:
    for l in fl:
     z=json.loads(l)
     if z[0]=='prefix' and z[1]==k:pr[z[2],z[4],z[5]]=z[6:9]
     if z[0]=='finish' and z[2]==k and z[3] in D:raw[z[1]]=(z[9],z[10],z[11])
   for s,hys,ch,cross,called in zip(hy['tickets'],hy['candidates'],hy['chosen'],actual,ca,strict=True):
    h,t=s['h'],s['t'];g=po['g'][h];bg=ss['refs'][str(h)]['bit'];o=ss['profiles'][str(h)];poor=o[str(s['bad'])];good=o[str(s['good'])];claim=m.propose(raw[poor['id']],raw[good['id']],g)
    if claim is None:assert not ch;v=m.apply(None,s['bad'],0,None,None,[],[])
    else:
     e=hys[ch['learned']];assert (claim['t'],claim['forward'],claim['reverse'],claim['desired'])==(e['t'],e['inverse'],e['reverse'],e['goal']);pp=cross['learned'];ev=m.evidence(claim,bg,g,poor['z'],good['z'],(pp['f']['z'],pp['f']['got']),(pp['r']['z'],pp['r']['got']));assert ev.tolist()==pp['evidence'];v=m.apply(claim,s['bad'],s['gap'],ev,*pr[t,s['bad'],claim['t']]);pred=called['pred']['learned']
     diff=max(abs(v['predicted_before']-pred['before']),abs(v['predicted_after']-pred['after']));assert diff<1e-7;peak=max(peak,diff);cnt['crosses']+=1
    assert v['after']==called['commands']['after'] and v['before']==called['commands']['before'];cnt['pairs']+=1
 return i,dict(cnt),peak
def main():
 a=argparse.ArgumentParser();a.add_argument('--run',required=True);r=P/a.parse_args().run;C=j(r/'start.json')['cfg'];assert j(r/'exit.json')['complete'];ss={};t=Counter();peak=0.
 with ProcessPoolExecutor(max_workers=min(4,len(C['sources']))) as pool:
  for i,c,p in pool.map(check,[(i,r,C) for i in C['sources']]):ss[i]=c;t.update(c);peak=max(p,peak)
 write(r/'portable_replay.json',dict(counts=t,sources=ss,maximum_prediction_error=peak,recipient_outcomes_used_for_decisions=0));print(t,peak)
if __name__=='__main__':main()
