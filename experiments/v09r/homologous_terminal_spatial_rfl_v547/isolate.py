import quick as T
from quick import *
def analyze(i):
 c,H,q=warm(root(P,20,i))
 rows=[];cost=[]
 for b in range(1,6):
  h=H;left=1024;step=0;p=q;lost=0;first=None;z=0
  while left:
   v=play(c,b*10000+step,p,left);step+=1;left-=v['n']
   if v['y']==None:break
   z+=1-v['y'][2]
   h=(h+[packet(p,v,b)])[-L:]
   if not left:break
   l=[t for t in h if t[2]==b]
   Q=proposals(h)[0];C=proposals(l)[0]
   p0=plain(T.w,'r',l,C,b,False)
   p1=plain(T.w,'r',l,Q,b,False)
   stats=[p0!=p1,p0 not in Q,p1 not in C,p1!=p and any(u[0]==p1 and u[1]['y'][2] for u in h if u[2]!=b),p0==p,p1==p]
   rows.append(stats)
   if p0!=p1 and first==None:first=1 if p0 not in Q else 2
   p=p1
  H=h;cost.append((z,first or 0))
 return cost,rows
if __name__=='__main__':
 check()
 rows=pickle.loads(Path('av.pkl').read_bytes())
 with Pool(11,initializer=init) as p:
  t=gather(p,'isolated',analyze,range(512))
 a=np.array([z[0] for z in t]);L=a[:,:,0];s=a[:,:,1]
 assert np.array_equal(L,[v['local']['caps'] for v in rows])
 D=np.array([v['clear']['caps'] for v in rows])-L
 assert not np.any(D[s==0])
 x=np.array([q for g in t for q in g[1]])
 out={'choices':len(x),'different':x[x[:,0]==1].sum(0).tolist(),'first_split':[(int((s==j).sum()),int(D[s==j].sum()),ci(np.where(s==j,D,0).sum(1))) for j in (0,1,2)]}
 put('isolation.json',out);print(out)
