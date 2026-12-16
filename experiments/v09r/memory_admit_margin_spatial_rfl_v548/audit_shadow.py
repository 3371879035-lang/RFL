from audit548 import *
def summary(g,f):
 a=pk('term'+str(g));rows=pk(f)
 assert len(rows)==len(a)==256
 gains=[];same=0;flips=0;closed=[]
 for (r,ls),row in zip(a,rows):
  assert row['r']==r and len(ls)==8
  z=[]
  for (q,l,other,ys),(f,tr,y) in zip(ls,row['learn']):
   assert q==f and l==tr and len(ys)==16 and set(ys)<={0,1}
   if q==other:
    same+=1;assert ys==y
   flips+=ys!=y;z.append(sum(ys)-sum(y))
  gains.append(z)
  closed.append(sum(sum(u[2]) for u in row['plus'])-sum(sum(u[2]) for u in row['learn']))
 v=np.array(gains).sum(1)
 return dict(changed=2048-same,flips=flips,all=ci(v),seen=ci(v[1::2]),unseen=ci(v[::2]),closed=ci(closed),other_path=ci(closed-v))
if __name__=='__main__':
 result={str(g):summary(g,f) for g,f in [(22,'sv'),(33,'srv')]}
 p=Path('terminal_diag.json')
 if p.exists():assert js(p)==json.loads(dump(result))
 else:p.open('x').write(dump(result))
 for g,z in result.items():print(g,z['changed'],z['flips'],z['all'],z['seen']['total'],z['unseen']['total'],z['closed']['total'])
