from scipy.stats import nct,t
import math
ALPHA={"memory":.05/3}
def continuous(v,frame,group,panel):
 alpha=ALPHA[group];a=v['mean']/2;sd=v['sd']
 def power(n):
  if n<2 or a<=0 or sd<=0:return 0.
  return float(nct.sf(t.isf(alpha,n-1),n-1,math.sqrt(n)*a/sd))
 low=1;high=2
 while high<2**30 and power(high)<.8:high*=2
 if power(high)<.8:high=None
 else:
  while high-low>1:
   mid=(high+low)//2
   if power(mid)>=.8:high=mid
   else:low=mid
 return dict(observed=v,alpha=alpha,half=a,panel=panel,required_valid=high,needed=math.ceil(high*frame/v['n']) if high else None,at4096=power(4096*v['n']//frame))
