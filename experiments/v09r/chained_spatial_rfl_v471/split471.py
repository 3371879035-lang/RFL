"""Only historical development panels. Exact screening by divergence from recorded native actions."""
import sys,json,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'spatial_receipt_rfl_v470'))
import world470 as w
def diverge(z,q,deadline):
 X,Y,k=q;h=k%8;org=None
 for i,row in enumerate(z['spatial'][:deadline]):
  xy=row[:2];reach=row[13:21]
  if org is None:
   if not(row[5] and w.site_dist(xy,(X,Y))<=2 and reach[h]>=3):continue
   org=xy
  elif (row[5] and w.site_dist(xy,org)>=4) or not reach[h]:break
  if row[4]!=h+8*int(k>=8 and row[21] and row[22]<=10 and reach[h]>=4):return True
 return False
def one(x):
 r=x['root'];c=w.context(r);f=x['f'];p=tuple(f['pre']['p']);b=w.base(c);out=[]
 for i,receipt in enumerate(f['pairs']):
  if not w.repair(*receipt):continue
  initial=f['v'];paid=[w.roll(c,11+i,pg) for pg in (b,p)]
  # All public addresses seen on any allowed trajectory, even sites outside the old top eight.
  # Every cardinal direction, both gaits; runtime legality checked on native tape.
  oldmenu=set(w.routes(initial));menu={(*s['xy'],k+boost) for v in [initial,*paid] for s in v['sites'] for k in (0,2,4,6) for boost in (0,8)}
  full=tuple(f['rows'][i]['full']['q'][1:]);wins={};ts=[]
  for j in range(4):
   t=4000+4*i+j;o,d=[w.roll(c,t,pg,receipt=True) for pg in (b,p)];re=w.repair(o,d);hits=[]
   if re:
    for q in sorted(menu):
     if not diverge(o,q,o['when'][0]) or not diverge(d,q,o['when'][0]):continue
     m=w.roll(c,t,(p[0],*q)); 
     if not m['y'][2]:continue
     u=w.roll(c,t,(b[0],*q));z=[dict(w.trim(v),bypass=o['ev'][0] not in v['path']) for v in (o,d,u,m)];k=w.kind(z)
     if k:hits.append([q,k]);wins[q]=wins.get(q,0)+1
   ts.append(dict(t=t,repro=re,hits=hits,menu=any(q in oldmenu for q,k in hits),same=any(q[:2]==full[:2] for q,k in hits),picked=any(q==full for q,k in hits)))
  out.append(dict(r=r,i=i,selected=full,choices=len(menu),best=max(wins.values(),default=0),ts=ts))
 return out
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=10) as ex:rows=sum(ex.map(one,w.read('dev1.json')),[])
 ts=[z for a in rows for z in a['ts']]
 res=dict(receipts=len(rows),total=len(ts),repro=sum(t['repro'] for t in ts),any=sum(bool(t['hits']) for t in ts),same=sum(t['same'] for t in ts),menu=sum(t['menu'] for t in ts),picked=sum(t['picked'] for t in ts),fixed=sum(a['best'] for a in rows))
 (D/'split.json').write_text(json.dumps(dict(stat=res,rows=rows)));print(res)

