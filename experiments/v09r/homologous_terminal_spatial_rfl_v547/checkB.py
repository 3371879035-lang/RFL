from audit547 import *
from check import old
import gzip
def original():
 def it(tag):
  with gzip.open(old(546)/'dev'/f'{tag}0.gz','rt') as f:
   for r in f:yield json.loads(r)
 for a,b in zip(it('commit'),it('grade'),strict=True):
  if a.get('challenge',{}).get('key')!='local1':continue
  z=[np.array(v) for v in a['rank_features']]
  yield z,np.array(b['hold_menu']),z[0][:,1:16],a['r'],a['menu']
def probe(rows):
 b=read('bfit.json');coef=read('blend.json');allrows=[]
 for z,y,p,r,Q in rows:
  X=project(z,p,b)
  v=(1-p[0,0])*p[:,6]-p[0,0]*p[:,12];d=p[:,0]-p[0,0]
  alt=coef[0]*X+coef[1]*d
  t=y.sum(1);t=t-t[0]
  row=dict(root=r,held=not r%2,max_same=int(max(t)),same=not bool(t.any()),support=0)
  for j in [0,1]:
   a=y[:,j::2].sum(1);c=y[:,1-j::2].sum(1)
   row['support']+=int(c[a.argmax()]-c[0])
  for k,val in [('raw',v),('xor',X),('abs',d),('blend',alt)]:
   j=int(1+val[1:].argmax())
   row[k]=[j,int(t[j]),int((val[j]>0)*t[j]),float(val[j]*24),('rollback' if j==1 else 'local' if Q[0][:4]==Q[j][:4] else 'rebuild')]
  allrows.append(row)
 result={}
 for group,G in [('all',allrows),('seen',[r for r in allrows if not r['held']]),('held',[r for r in allrows if r['held']])]:
  info=dict(n=len(G),zero=sum(a['same'] for a in G),split=sum(a['support'] for a in G),same=sum(a['max_same'] for a in G))
  for k in ['raw','xor','abs','blend']:
   v=np.array([r[k][1:4] for r in G])
   info[k]=dict(total=v.sum(0).tolist(),positive=int(sum(v[:,2]>0)),Q=[x.sum(0).tolist() for x in np.array_split(v[v[:,2].argsort()],4)],
    operations={op:[sum(r[k][-1]==op for r in G),sum(r[k][1] for r in G if r[k][-1]==op)] for op in ('rollback','local','rebuild')})
  result[group]=info
 return dict(groups=result,roots=allrows)
if __name__=='__main__':
 result={k:probe(x) for k,x in [('v546',original()),('first',raw('bv')),('fresh',raw('bv2'))]}
 for k,v in result.items():
  g=v['groups']['all']
  print(k,g['n'],g['zero'],g['split'],[g[n]['total'][:2] for n in ['raw','xor','abs','blend']],g['blend']['operations'],g['blend']['Q'])
 Path('B_detail.json').write_text(json.dumps(result,indent=1))
