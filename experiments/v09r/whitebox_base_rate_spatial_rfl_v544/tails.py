from audit544 import *
res={}
for a in ['s','x','m','carry_S','carry_X']:
 rows=[]
 for r,g in zip(gz('dev/commit2.gz'),gz('dev/grade2.gz')):
  k='carry_R' if a.startswith('carry') else 'r'
  z=stats(r,g,k);w=stats(r,g,a)
  rows.append(dict(root=r['root'],diff=w['fail']-z['fail'],r=z['fail'],other=w['fail'],esc=z['esc']-w['esc'],blocks=[w['b'+str(i)]-z['b'+str(i)] for i in range(8)]))
 L=sorted(rows,key=lambda x:x['diff']);x=[v['diff'] for v in L]
 res[a]=dict(full=ci(x),median=float(np.median(x)),trim5=ci(x[5:-5]),tail5=[sum(x[:5]),sum(x[-5:])],rows=L)
 print(a,res[a]['full'],res[a]['median'],res[a]['tail5'],L[0],L[-1])
with open('tails.json','x') as f:json.dump(res,f,indent=1)
