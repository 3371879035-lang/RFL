"""Same tested whole candidate, different learned readings of what the test actually did. No interaction with simulator."""
from pathlib import Path
import numpy as np,json,gzip
from collections import Counter,defaultdict
from policy400 import prep
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,z):
 with p.open('x',encoding='utf8') as f:json.dump(z,f,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist())
def u(r,y,g):return -1 if r&~y else int(bool(y&~r&g))
def category(a,b):
 tr,x=a;ts,y=b;prefix=lambda seq,i:[row[i] for row in seq]
 ask=any(p!=q for p,q in zip(x,y));act=any(p!=q for p,q in zip(prefix(tr,2),prefix(ts,2)));states=[v[:2] for v in tr]!=[v[:2] for v in ts]
 return 3 if states else 2 if act else 1 if ask else 0
def collect(r,i,ph,nn,lib):
 rows=[]
 for pn in range(nn):
  d=r/str(i)/f'{pn:03}_{ph}';public=dict(np.load(d/'public_before.npz'));prefix={};survey={};nom={};fin={};menus={}
  with gzip.open(d/'family_paths.jsonl.gz','rt',encoding='utf8') as f:
   for line in f:
    if line.startswith(('["U","future",','["T","future",')):continue
    k,stage,tag,*t=json.loads(line)
    if tag=='menu':menus[k,t[0]]=t[2:]
    elif tag=='question' and t[0]=='fixed':
     role,h,who,slot,q,pid,old=t;assert h==who;survey[k,h,slot]=q
    elif tag=='nominate_whole' and t[0]=='fixed':
     role,h,who,ix,pid,before,v=t;assert h==who;nom[k,h]=ix
    elif tag=='retain' and t[0]=='fixed':
     role,h,ix,x,dy,po=t;fin[k,h]=x
    elif tag=='finished':
     sid,h,rt,tape,pid,e,dc,y,tr,req=t;assert tape<3;prefix[k,h,tape,pid]=(y,tr,req)
  for k in ['U','T']:
   facts=j(d/(k+'_families.json'));Root=facts['roots'];g=facts['g'];b=facts['b'];learn={a['h']:float(np.asarray(a['ground'])[:,nom[k,a['h']]].mean()) for a in j(d/(k+'_all.json'))} if ph=='practice' else {}
   for h,hf in facts['pairs']:
    ids,mu,_,rand=menus[k,h];n=nom[k,h];e=lib['rules'][ids[n]]['e'];D=lib[e];X=D['x'];x=prep(public[k+'_x'][h],b[h],g[h],facts['legal'][h]);dist=np.mean(((X-x)/(X.std(0)+.3))**2,1);w=np.exp(-2*(dist-dist.min()));w/=w.sum();H=D['Y'][:,[list(D['i']).index(pid) for pid in ids]];mm=w@H;assert np.allclose(mu,mm);sdev=np.sqrt(w@((H-mm)**2));neg=w@(H[:,n]<0);pos=w@(H[:,n]>0);base=[mu[n],sdev[n],neg,pos,mu[n]-min(mu),mu[n]-max(mu),float(e!=b[h]),float(k=='T')];economic=[];phys=[];dt=[];cls=[]
    for t,q in enumerate([survey[k,h,0],survey[k,h,1],n]):
     ref=prefix[k,h,t,-2][0];baseline,tr,req=prefix[k,h,t,-1];y,ta,ra=prefix[k,h,t,ids[q]];dy=u(ref,y,g[h])-u(ref,baseline,g[h]);label=category((ta,ra),(tr,req));assert label>=2 or (dy==0 and y==baseline);dt.append(dy);cls.append(label);corr=float(w@((H[:,n]-mm[n])*(H[:,q]-mm[q]))/(.01+sdev[n]*sdev[q]));same=float(n==q);base.extend([same,corr,mu[q]]);economic.extend([dy,abs(dy),dy*same,dy*corr]);v=np.eye(4)[label,:3];phys.extend([*v,*(v*same),*(v*corr)])
    rows.append(dict(i=i,k=k,panel=pn,h=h,root=Root[h],nom=n,rule=ids[n],baseline=fin[k,h],tests=dt,cls=cls,hi=base,hf=base+economic,rc=base+economic+phys,target=learn.get(h)))
 return rows
def fit(rows,tag):
 X=np.asarray([r[tag] for r in rows]);Y=np.array([r['target'] for r in rows]);m=X.mean(0);sd=X.std(0);sd[sd<1e-8]=1;Z=(X-m)/sd;lam=12.;W=np.linalg.solve(Z.T@Z+lam*np.eye(Z.shape[1]),Z.T@(Y-Y.mean()));return dict(offset=float(Y.mean()),w=W,m=m,sd=sd,n=len(rows))
def run():
 r=P/'family1';C=j(r/'start.json')['cfg'];assert j(r/'exit.json')['complete'];d=P/'receipt1';d.mkdir();lib={e:dict(np.load(P/'library1'/f'early_{e}.npz')) for e in range(4)};lib['rules']=j(P/'library1/rules.json');tr=[z for i in C['sources'] for z in collect(r,i,'practice',C['practice_panels'],lib)];put(d/'training_counts.json',dict(n=len(tr),by_source=Counter(z['i'] for z in tr)))
 # Freeze all 8 heads before opening ANY new recipient investigation.
 weights={i:{tag:fit([x for x in tr if x['i']!=i],tag) for tag in ('hi','hf','rc')} for i in C['sources']};put(d/'models.json',weights);N=0
 for i in C['sources']:
  rec=collect(r,i,'blind',C['blind_panels'],lib);out=[]
  for rr in rec:
   assert rr.pop('target') is None;pred={n:float(m['offset']+((np.asarray(rr[n])-m['m'])/m['sd'])@m['w']) for n,m in weights[i].items()};out.append({**{k:v for k,v in rr.items() if k not in ['hi','hf','rc']},'pred':pred,'retain':{n:y>0 for n,y in pred.items()}})
  put(d/(str(i)+'_before_join.json'),out);N+=len(rec)
 put(d/'locked.json',dict(n=N,training=len(tr),output_files=[str(i)+'_before_join.json' for i in C['sources']]));print('frozen',N)
def score():
 r=P/'family1';d=P/'receipt1';n=j(d/'locked.json')['n'];C=j(r/'start.json')['cfg'];M=defaultdict(Counter);examples={};per=defaultdict(lambda:defaultdict(Counter))
 for i in C['sources']:
  RR=j(d/(str(i)+'_before_join.json'))
  with gzip.open(r/'readout2'/(str(i)+'_families.jsonl.gz'),'rt',encoding='utf8') as f:gg={(v['k'],v['panel'],v['h']):v for row in f if (v:=json.loads(row))['ph']=='blind'}
  assert len(gg)==len(RR)
  for v in RR:
   k=v['k'];case=gg[k,v['panel'],v['h']];nom=v['nom'];assert v['root']==case['root'] and case['ids'][nom]==v['rule'] and case['decisions']['fixed_force_nom']==nom;Y=np.asarray(case['ground'])[:,nom];y=float(Y.mean());c=case['decisions']['fixed'];assert c==v['baseline'] and c in [nom,-1];z={n:Y*int(keep) for n,keep in v['retain'].items()};z.update(native=Y*0,proposed=Y,fixed=Y*int(c>=0))
   def inc(n,**val):M[k+'/'+n].update(val);per[i][k+'/'+n].update(val)
   for name,yh in v['pred'].items():inc('cal/'+name,n=1,sq=(y-yh)**2,bias=yh-y,pred=yh,truth=y)
   for name,zv in z.items():inc('arm/'+name,n=1,tapes=len(Y),utility=int(sum(zv)),help=int((zv>0).sum()),harm=int((zv<0).sum()),retained=int(v['retain'].get(name,name=='proposed' or (name=='fixed' and c>=0))))
   for name,other in [('rc','hf'),('rc','hi'),('hf','hi'),('rc','fixed')]:
    delta=z[name]-z[other];inc('paired/'+name+':'+other,n=1,changed=int(v['retain'][name]!=(v['retain'][other] if other in v['retain'] else (c>=0))),utility=int(sum(delta)),positive_families=int(sum(delta)>0),negative_families=int(sum(delta)<0),help=int((delta>0).sum()),harm=int((delta<0).sum()))
    key=k+'/'+name+':'+other+('/help' if y*(v['retain'][name]-(int(v['retain'].get(other,c>=0))))>0 else '/harm')
    if name=='rc' and other=='hf' and sum(delta)!=0 and key not in examples:examples[key]={**v,'future':Y}
   for t,(dy,cl) in enumerate(zip(v['tests'],v['cls'])):
    inc('tested/'+str(cl),trials=1,zero=int(dy==0),help=int(dy>0),harm=int(dy<0))
    if t==2:inc('confirmation/'+str(cl),n=1,observed=dy,zero=int(dy==0),future=y,positive_families=int(y>0),harmful_families=int(y<0),nonzero_after_zero=int(dy==0 and y!=0))
  assert len(RR)==len(gg)
 assert sum(v['n'] for k,v in M.items() if k.endswith('/arm/rc'))==n;put(d/'result.json',dict(metrics=dict(M),by_source={i:dict(v) for i,v in per.items()},examples=examples));print('joined',n)
if __name__=='__main__':
 import sys
 (score if '--join' in sys.argv else run)()

