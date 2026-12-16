from voi471 import *
from scipy.stats import t
def stat(data,g):
 res=evaluate(data,g);d=[]
 for x in data:
  a=x['arms'][0];n,s,b=ys(a);first=prediction(g[0],a['x1'])>0;second=a['can2'] and prediction(g[0],a['x2'])>0
  d.append(n-(b if second else s) if first else 0)
 lo=np.mean(d)-t.ppf(.95,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d))
 return dict(arms=res,stop_lower95=float(lo),passed=bool(lo>0 and res[0]['gated_fail']<=res[0]['always_fail'] and 0<res[0]['first_buy']<len(data)))
if __name__=='__main__':
 import sys
 tag=sys.argv[1];off=int(sys.argv[2]);g=fit_gate(tag,2380,off,192);data=cases(tag,2382,96,off,g);put(tag+'_gatecheck.json',data);s=stat(data,g);put(tag+'_gatestat.json',s);print(s)

