"""Frozen-policy mediation. Only proposals vs scoring change; same simulator and history length."""
import history_probe as hp
from history_probe import *
def probe(row):
 c=W.context(row['r']);o=W.incumbent(c)
 sp.NO_GATE=not gate
 w=(hp.nets,hp.cfg)
 M,old,tr,_=block(c,0,o,[],0,'r',w)
 assert tuple(row['old'])==old
 table=[]
 for pool,read in [(False,False),(True,False),(False,True),(True,True)]:
  h=list(M);total=[]
  for b in range(1,6):
   q=old;left=BUDGET;n=cap=switch=rev=0
   while left:
    v=play(c,b*10000+n,q,left);n+=1;left-=v['n']
    if v['y'] is None:break
    cap+=1-v['y'][2]
    h=(h+[packet(q,v,b)])[-L:];local=[u for u in h if u[2]==b]
    menu=proposals(h if pool else local)[0]
    new=choose(w,'r',h if read else local,menu,b,left<256)
    switch+=int(new!=q);rev+=int(q!=new and v['y'][2]);q=new
   if pool==read:assert cap==loss(row['keep' if pool else 'clear'][b-1][1])
   total.append([cap,switch,rev])
  table.append(total)
 return table
def init2(src,g):
 global gate
 gate=g;init_probe(src)
if __name__=='__main__':
 src,name,g=sys.argv[1:]
 with Pool(11,initializer=init2,initargs=(src,int(g))) as p:
  v=np.array(list(p.map(probe,readlog(Path(src)/'commit1.gz'),chunksize=2)))
 np.save(name+'.npy',v)
 z=v.sum(2);A,B,C,D=z[:,:,0].T
 res=dict(totals=z.sum(0).tolist(),blocks=v.sum(0)[:,:,0].tolist(),pool=ci((A-B+C-D)/2),read=ci((A-C+B-D)/2),interaction=ci(B+C-A-D))
 put(name+'.json',res);print(res)
