from loop474 import *
from scipy.optimize import minimize
ROLES=['rfl','ordinary'];CLASSES=['deploy','probe','transfer','once']
def extract(r,review=False):
 return [l for b in r for l in b['log'] if l['k']!='entry' and l['left']>=256 and (review or l['k']!='review')]
def rows(arg):
 r,g=arg;A=[]
 for role in ROLES:
  m=blank()
  if r%2:m['commit']=(2,0,0,28 if r%4==1 else 30)
  blocks=[policy(context(r,j,int(j==2)),role,m,g[role] if g else None) for j in range(3)]
  A.append([[l['cl'],l['raw'],l['y'][2],l['k'],l['prob'],l['n']] for l in extract(blocks,True)])
 return dict(r=r,arms=A)
def affine(obs):
 x=np.array([l[1] for l in obs]);y=np.array([l[2] for l in obs]);x=np.log(np.clip(x,.0001,.9999)/np.clip(1-x,.0001,.9999))
 def nll(w):
  a=w[0]+w[1]*x;return (np.logaddexp(0,a)-y*a).sum()+.5*(w[0]**2+(w[1]-1)**2)
 return minimize(nll,[0.,1.],bounds=[(-8.,8.),(.05,5.)]).x.tolist()
def fit(data):
 out={}
 for i,role in enumerate(ROLES):
  out[role]={}
  for k in CLASSES:
   z=[l for b in data for l in b['arms'][i] if l[0]==k and l[3]!='review'];assert z,(role,k)
   out[role][k]=affine(z)
 return out
def main():
 rs=list(roots('cal'));z=pool(rows,[(r,None) for r in rs[:72]]);put('cal_first.json',z);g=fit(z);put('cal_first_coeff.json',g)
 b=pool(rows,[(r,g) for r in rs[72:]]);put('cal_onpolicy.json',b);put('cal.json',fit(b))
if __name__=='__main__':main()

