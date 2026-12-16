from features492 import *
def run(r):
 c=context(r);q=incumbent(c);v=roll(c,0,q,receipt=True);pool=candidates(v,q);n=0
 for a in select_diverse(pool,5,random.Random(r)):
  u=roll(c,1,a,receipt=True)
  opts=list(candidates(u,a))
  for z,pl,b in ((v,opts,False),(v,[single_b(q,t) for t in opts],False),(u,opts,True)):
   assert divergence(z,pl,b)==divergence(z,pl,b,True)
   n+=len(pl)
 return [r,n]
if __name__=='__main__':
 v=pool(run,roots('wire'),4)
 put('replay_check.json',v);print(v)
