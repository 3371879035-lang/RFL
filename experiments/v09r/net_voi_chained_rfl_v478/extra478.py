from fork478 import *
def extra(r):
 role=roles[(r//2)%2];g=read('initial.json')[role];m=blank();rows=[]
 for j in range(8):
  c=context(r,j,int(j>=4));old=copy.deepcopy(m)
  b=policy(c,role,m,g,visits=7-j,mode='off')
  slots=[l for l in b['log'] if l.get('decision')]
  # early and later opportunities; evaluate each separately against same no-probe continuation
  for k in (seed(r,j,'early')%2,2+seed(r,j,'late')%3):
   if k<len(slots):rows.append(pair(c,role,old,g,b,slots[k],7-j,'off'))
 return dict(r=r,role=role,pairs=rows,physical=8*H+sum(z['left'] for z in rows))
if __name__=='__main__':
 if True:os.environ['V478_PILOT']='yes'
 a=pool(extra,roots('extra'));put('extra.json',a)
 d=fit(read('fork.json')+a);put('direct.json',d);print(d['n'],d['slope'],d['offset'],d['beta'],d['grid'],flush=True)
