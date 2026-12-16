"""Stored verification: task receipts, actions actually sent, observed consequences. No simulator or model import."""
from read398 import P,J,U,store,regr,K
from collections import Counter,defaultdict
import gzip,json,numpy as np
from pathlib import Path
O=[4,0,1,2,3];N=['value','ground','random']
def read_raw(d,stage):
 markers={'cal':[],'questions':['source','first_witness','paid_question','third_receipt','third_action','third_grade'],'trial':['held_actions','held_grade'],'blind':['held_actions','held_grade']}[stage]
 cur='ordinary';m=[];ob={};t={};r={};send={};per={}
 for z in readlines(d/'paths.jsonl.gz'):
  op=z[0]
  if op=='stage':cur=z[1];m.append(cur)
  elif op=='receipt':
   _,k,h,e,c=z;assert (k,h,e) not in ob;ob[k,h,e]=(cur,c)
  elif op=='send5':
   _,n,k,h,root,v,did,o5,a=z;assert (k,n) not in send;send[k,n]=h,root,v,did,o5,a
  else:
   assert op=='finish'
   _,n,k,h,rt,real,bit,body,req,exe=z;assert exe==[q[2] for q in body[:len(req)]] and (k,n) not in t
   if len(body)>5:assert send.pop((k,n))==(h,rt,req[4],exe[4],body[5][0]+[body[5][1]],req[5]) and req[5]==real
   else:assert real==-3
   t[k,n]=(cur,h,rt,bit,len(body),real,req,body[:6])
 assert not send and m==markers
 for z in readlines(d/'references.jsonl.gz'):
  if z[0]=='finished':
   _,n,k,h,rt,tag,p,bit,body,req,exe=z;assert tag=='reference' and p==0 and exe==[q[2] for q in body[:len(req)]] and (k,n) not in r;r[k,n]=(h,rt,bit,len(body))
 return t,r,ob
def readlines(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:yield json.loads(l)
def action(rule,x):
 side=rule['kind']=='flat' or (float(np.array(x)@rule['vec']) if rule['cut']<0 else x[rule['cut']])*rule['dir']>=rule['edge']*rule['dir']
 return (int(rule['hi' if side else 'lo']),np.array(rule['yhi' if side else 'ylo']))
def top(ys):return max(O,key=lambda a:ys[a])
def sameprog(a,b):return a==b
def getv(obj,a):return obj[str(a)] if str(a) in obj else obj[a]
class Panel:
 def __init__(self,d,stage):
  self.d=d;self.stage=stage;self.t,self.r,self.obs=read_raw(d,stage);self.seen=set();self.seenr=set();self.info={k:dict(np.load(d/(k+'_original_early.npz'))) for k in K}
  cnt=J(d/'cost.json')['counts'];assert cnt['episodes']==len(self.t)+len(self.r) and cnt['steps']==sum(q[4] for q in self.t.values())+sum(q[3] for q in self.r.values())
 def read(self,k,h,a,row,allowed=None):
  self.seen.add((k,row['id']));stage,hh,rt,y,steps,real,req,body=self.t[k,row['id']];z=self.info[k];e=int(z['b'][h]);_,ob=self.obs[k,h,e];assert int(z['root'][h])==rt==ob['root'] and hh==h and row['bit']==y and row['steps']==steps
  assert len(req)<=4 or req[4]==e
  assert real==(-3 if ob['nat']<0 else a if a<4 else ob['nat'])
  if len(body)>5:assert ob['did']==body[4][2] and ob['o5']==body[5][0]+[body[5][1]] and ob['o4']==body[4][0]+[body[4][1]]
  if allowed:assert stage in allowed,(stage,allowed)
  return y
 def ref(self,k,h,row):
  self.seenr.add((k,row['id']));hh,rt,b,ns=self.r[k,row['id']];assert hh==h and rt==self.info[k]['root'][h] and b==row['bit'] and ns==row['steps'];return b
 def delta(self,k,h,row,b,allowed):
  den=self.ref(k,h,b);g=int(self.info[k]['g'][h]);vals={int(a):U(den,self.read(k,h,int(a),entry,allowed),g) for a,entry in row.items()};return np.array([vals.get(a,np.nan)-vals[4] for a in range(5)])
 def costcheck(self):assert self.seen==set(self.t) and self.seenr==set(self.r)

