"""File-only reconstruction. No policy or environment imports, no resampling."""
import hashlib,json,sys,math
from pathlib import Path
import numpy as np
from scipy.stats import beta,t
D=Path(__file__).resolve().parent
def read(s):return json.loads((D/(s+'.json')).read_bytes())
def sha(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def rows(s,b,n):
 z=read(s);assert [a['r'] for a in z]==list(range(b*10**12,b*10**12+n));return z
def ci(x):
 a=np.asarray(x,float)
 if not len(a):return dict(n=0,mean=None,lo=None,hi=None)
 m=float(a.mean());off=t.ppf(1-.05/4,len(a)-1)*a.std(ddof=1)/math.sqrt(len(a)) if len(a)>1 else None
 return dict(n=len(a),mean=m,lo=float(m-off) if off is not None else None,hi=float(m+off) if off is not None else None)
def pos(d):return d['lo'] is not None and d['lo']>0
def failures(b):
 L=b['log'];assert sum(v['n'] for v in L)==1536 and all(v['n']>0 for v in L)
 a=np.array(b['route_counts']);direct=np.zeros_like(a)
 for l in L:
  if l['y'] is None:continue
  y=l['y'];direct[b['opts'].index(l['q'])]+=[1,y[2],(1-y[2])*l['n']/256,y[0],y[1]]
 assert np.allclose(a,direct)
 return [sum(v['y'] is not None and not v['y'][2] for v in L if v['k']==k) for k in ('entry','probe','deploy')]
def up(k,n):return 1. if not n or k==n else float(beta.ppf(.95,k+1,n-k))
def signs(y):return int(np.sign(y))
def pairgate():
 Z=rows('pairs',2430,192);P=rows('predictions',2430,192);G=rows('pairgrade',2430,192);c=[0,0];dc=[0,0];arm={k:0 for k in P[0]['rows'][0]};ab=arm.copy();gap=[];flips=allflips=0;nonzero=0;usable=0
 for z,p,g in zip(Z,P,G):
  assert digest([z['q'],*z['pair'],z['d']])==p['key']==z['key']
  a,b=z['pair'];ds=[sum(y[a]['y'][2]-y[b]['y'][2] for y in mm) for mm in z['d']];cs=[sum(y[0]['y'][2]-y[1]['y'][2] for y in mm) for mm in g['confirm']]
  fl=any(arm_['full']['sign']*arm_['repeat']['sign']<0 for arm_ in p['rows']);allflips+=fl
  for rr in p['rows']:
   for v in rr.values():assert v['sign']==(signs(v['delta'][2]) if abs(v['delta'][2])>.04 else 0)
  nonzero+=int(cs[0]*cs[1]<0)
  if ds[0]*ds[1]>=0:continue
  dc[int(ds[0]<0)]+=1
  if not all(d*q>0 for d,q in zip(ds,cs)):continue
  usable+=1;c[int(ds[0]<0)]+=1;flips+=fl;d=0
  for j,rr in enumerate(p['rows']):
   for k,v in rr.items():arm[k]+=v['sign']==signs(cs[j]);ab[k]+=v['sign']==0
   d+=int(rr['full']['sign']==signs(cs[j]))-int(rr['wrong']['sign']==signs(cs[j]))
  gap.append(d/2)
 diff=ci(gap);upper=up(flips,usable)
 return dict(roots=len(Z),discovery=dc,confirmed=c,correct=arm,abstain=ab,decisions=2*usable,full_minus_wrong=diff,false_repeat=[flips,usable],repeat_upper=upper,all_repeat_flip=[allflips,len(Z)],validation_reversal_any_orientation=nonzero,passed=bool(min(c)>=32 and pos(diff) and upper<=.10))
def tail(a):return float(np.mean(sorted(a)[-math.ceil(len(a)*.1):]))
def transfergate():
 Z=rows('transfer',2440,96);G=rows('transfergrade',2440,96);by=[];swfail=[[],[]]
 for j in (0,1):
  invalid=genuine=carried=kept=srcs=good=false=allrev=0;gains=[];pa=[]
  for z,g in zip(Z,G):
   for i in (0,1):
    F=sum(failures(z['arms'][i]['br'][j]));failures(z['arms'][i]['src'])
    if j:swfail[i].append(F)
   r=z['arms'][0]['br'][j];src=r['src'];old=r['old'];qs=r['opts'];end=r['held'];srcs+=src[1]>=0
   if min(old[1],src[1])<0:continue
   carried+=1;ii=qs.index(old);jj=qs.index(end);alts=[i for i,q in enumerate(qs) if i!=ii and q[0]==old[0]]
   seen=any(v['q']==old and v.get('rh',-1)>=0 for v in r['log']);tested=any(v['q']==end and v['y'] is not None for v in r['log'])
   rev=end[1:]!=old[1:] and seen and tested;assert rev==r['rev'];allrev+=rev
   if not alts:continue
   d,c=np.array([[[k['y'][2] for k in t] for t in bank] for bank in g['br'][j]]).mean(1)
   best=max(alts,key=lambda i:d[i]);delta=d[best]-d[ii];delta2=c[best]-c[ii]
   if delta>=.25 and delta2>=.25:
    invalid+=1;genuine+=rev;kept+=bool(rev and end[0]==old[0]);gains.append(float(c[jj]-c[ii]) if rev else 0.)
   if d[ii]>=max(d[i] for i in alts) and c[ii]>=max(c[i] for i in alts):good+=1;false+=rev
  by.append(dict(source_routes=srcs,carried=carried,all_revoked=allrev,invalid=invalid,revoked=genuine,kept_local=kept,all_invalid_escape_gain=ci(gains),validated_good=good,false_revoked=false))
 a,b=by;t0,t1=map(tail,swfail)
 return dict(stable=a,changed=b,tail_failures=[t0,t1],passed=bool(b['invalid']>=12 and pos(b['all_invalid_escape_gain']) and a['validated_good'] and a['false_revoked']/a['validated_good']<=.1 and t0<=t1))
def speedgate():
 Z=rows('streams',2450,64);G=rows('streamgrade',2450,64);per=[[],[]]
 for z,g in zip(Z,G):
  for i in (0,1):
   fs=np.array([failures(b) for b in z['arms'][i]]);esc=np.array([sum(q['y'][2] for q in a[i]) for a in g['bl']]);cp=next((k+1 for k in range(2,8) if min(esc[k-2:k+1])>=2),None)
   per[i].append([fs[:2].sum(),fs.sum(),(cp or 8)*1536,esc.sum()/32,cp is not None,*fs.sum(0)])
 R,O=map(np.array,per);ds=[ci(d) for d in (O[:,0]-R[:,0],O[:,1]-R[:,1],O[:,2]-R[:,2],R[:,3]-O[:,3])]
 return dict(arms=[dict(first=int(a[:,0].sum()),total=int(a[:,1].sum()),mean_steps=a[:,2].mean(),escapes=int(round(a[:,3].sum()*32)),grade_episodes=2048,attained=int(a[:,4].sum()),fail_by_phase=a[:,5:].sum(0).astype(int).tolist(),worst_decile=tail(a[:,1])) for a in (R,O)],savings=ds,passed=bool(pos(ds[0]) and pos(ds[1]) and ds[2]['mean']>=0 and ds[3]['mean']>=0))
def result():
 for n in ('dev_freeze','dev_seal','dev_scored'):
  for f,h in read(n)['sha'].items():assert sha(f)==h,f
 assert read('dev_freeze')['ns']<read('dev_seal')['ns']<read('dev_scored')['ns']
 assert all((D/(f+'.json')).stat().st_mtime_ns>=read('dev_seal')['ns']-1_000_000 for f in ('pairgrade','transfergrade','streamgrade'))
 w=rows('wire',2410,4);assert all(z['matched'] and z['sealed'] and z['closed_updates']>0 for z in w)
 a,b,c=pairgate(),transfergate(),speedgate()
 return dict(status='STAGE0_PASS' if all(z['passed'] for z in (a,b,c)) else 'STAGE0_NO_GO',wiring=w,fit=read('fitstat'),mechanism=a,withdrawal=b,learning=c,hashes={p.name:sha(p.name) for p in sorted(D.iterdir()) if p.is_file() and p.name not in ('README.md','RESULTS.json')})
if __name__=='__main__':
 r=result()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as o:json.dump(r,o,ensure_ascii=False,allow_nan=False,indent=2)
 if (D/'RESULTS.json').exists():assert r==read('RESULTS')
 print('VERIFIED',r['status'])

