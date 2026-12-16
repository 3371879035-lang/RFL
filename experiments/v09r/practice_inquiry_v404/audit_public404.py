"""Independent raw read of the identity-free ordinary actor's new prospective tasks."""
from pathlib import Path
import json,sys,gzip,csv,hashlib
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from audit_reuse404_r2 import delta,u
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def panel(d):
 i=int(d.parent.name);data=list(map(json.loads,gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8')));R=[];C=Counter()
 for k in 'UT':
  raw={};ref={};idx={};lock={}
  for l,z in enumerate(data):
   if z[0]!=k:continue
   tag=z[2]
   if tag=='episode':idx[z[3]]=l;raw[z[3]]=(z[4],z[5],z[6],None,z[8],z[9],z[10],None);C.update(episodes=1,steps=len(z[9]))
   if tag=='edit':idx[z[3]]=l;raw[z[3]]=(z[4],z[5],z[6],z[7:10],z[11],z[12],z[13],z[10]);C.update(episodes=1,steps=len(z[12]),conditional_edits=1)
   if tag=='ref':idx[z[3]]=l;ref[z[3]]=z;C.update(episodes=1,refs=1,steps=len(z[6][8]))
   if tag=='commit_ordinary_requests':lock[z[3]]=l,z
  for r in j(d/(k+'_cases.json')):
   h=r['h'];rt=r['root'];g=r['g'];m=r['menu'];es=r['es'];pp=r['p'];ui={int(s):v for s,v in r['ids'].items()};rf=r['rf'];nr=ref[rf];t,z=lock[h];assert z[4:]==[rt,g,m,es,pp,r['draw']] and set(ui)==set(pp.values()) and nr[4:6]==[h,-1] and nr[6][4]==rt and t<min(idx[s] for s in ui.values())<=max(idx[s] for s in ui.values())<idx[rf]
   vals={};fir={};chs={};go={};st={};real={n:raw[ui[s]] for n,s in pp.items()}
   for n,s in pp.items():
    zh,tp,prog,op,y,tr,sb,fire=real[n];assert zh==h and tp==-1
    if s<7:assert prog==m[s] and op is None;fire=0
    else:
     ed=es[s-7];assert prog==m[ed['p']] and op==[ed['t'],ed['a'],ed['b']];ba=raw[ui[ed['p']]];tt=ed['t'];assert fire==(len(ba[6])>tt and ba[6][tt]==ed['a'])
     if fire:assert sb[:tt]==ba[6][:tt] and tr[:tt]==ba[5][:tt] and sb[tt]==ed['b']
     else:assert sb==ba[6] and tr==ba[5] and y==ba[4]
    vals[n]=u(nr[6][7],y,g);go[n]=int(bool(y&g));fir[n]=int(fire);par=es[s-7]['p'] if s>=7 else s;chs[n]=int(tr!=raw[ui[par]][5]);st[n]=len(tr)
   out=dict(i=i,k=k,w=int(d.name.split('_')[0]),root=rt,menu=pp,recipes=[[v['donor'],v['p'],v['t'],v['a'],v['b'],v['support']] for v in es],value=vals,success=go,fired=fir,changed=chs,steps=st);R.append(out)
 assert C==Counter(j(d/'usage.json')['native']);return R,C
def summarize(R):
 if not R:return {'n':0}
 methods=R[0]['menu'];o={}
 for n in methods:
  par='parent_'+n if 'parent_'+n in methods else n
  o[n]=dict(utility=float(np.mean([z['value'][n] for z in R])),success=float(np.mean([z['success'][n] for z in R])),chose_edit=sum(z['menu'][n]>=7 for z in R),fired=sum(z['fired'][n] for z in R),different_from_parent=sum(z['changed'][n] for z in R),steps=float(np.mean([z['steps'][n] for z in R])),vs_base=delta([z['value'][n]-z['value']['base'] for z in R]),vs_exact_parent=delta([z['value'][n]-z['value'][par] for z in R]),vs_struct=delta([z['value'][n]-z['value']['struct'] for z in R]))
 return dict(n=len(R),methods=o)
def main():
 root,pr,fit,attempt,out=[P/x for x in sys.argv[1:6]];out.mkdir();start=j(root/'start.json');S=start['sources'];ee=j(root/'exit.json');assert ee['complete'] and hashlib.sha256((fit/'model.pkl').read_bytes()).hexdigest()==start['weights'] and hashlib.sha256((fit/'admission.json').read_bytes()).hexdigest()==start['admission'];D=j(fit/'admission.json');don={};ft=j(pr/'banks.json')
 for i in S:
  for w in range(ft[str(i)]['waves']):
   for k in 'UT':
    for r in j(attempt/str(i)/(f'{w:03}_practice')/(k+'_cases.json'))['samples']:
     if 'q' not in r:continue
     p=r['nom']['active']
     if p not in (2,3):continue
     u0,a,b=r['actions'][r['loc']['active']];don[i,k,r['root']]=(0 if p==2 else r['j'],u0,a if p==2 else b,b if p==2 else a,int(p==r['keep']['active']))
 R=[];C=Counter();seen=set()
 with ProcessPoolExecutor(min(len(S),4)) as pool:
  for rs,ct in pool.map(panel,sorted(p.parent for p in root.glob('[0-7]/*/usage.json'))):
   C.update(ct)
   for r in rs:
    i,k,rt=r['i'],r['k'],r['root'];assert (i,k,rt) not in don and (i,k,rt) not in seen;seen.add((i,k,rt))
    for donor,*key in r['recipes']:assert tuple(key)==don[i,k,donor]
    for n in ('rich','struct'):assert r['menu']['admitted_'+n]==r['menu'][n if D[f'{i}:{k}'][n]['admit'] else 'base']
   R.extend(rs)
 sums=Counter();up=Counter()
 for v in ee['usage']:sums.update(v['use']);up.update(v['up'])
 assert sums==C
 res=dict(all=summarize(R),sources={str(i):summarize([r for r in R if r['i']==i]) for i in S},native=C,upstream=up,admissions={n:sum(q[n]['admit'] for q in D.values()) for n in ('rich','struct')})
 (out/'result.json').write_text(json.dumps(res,separators=(',',':')),encoding='utf8')
 with gzip.open(out/'recipients.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for r in R:f.write(json.dumps(r,separators=(',',':'))+'\n')
 print(len(R),C,res['admissions'],res['all']['methods']['admitted_rich'])
if __name__=='__main__':main()
