"""Independent enumeration of every potential receipt and proposed whole change on a development example; not fresh efficacy evidence."""
from policy439 import *
def main():
 lib=Library();ix=int(ar('dev')[0]);x=ar('x')[ix];rs=ar('r')[ix,0];rawx=x*lib.sc['sd']+lib.sc['mu'];rawr=rs*lib.sc['sr']+lib.sc['mr'];prep=lib.prep(rawx);mix=lib.mixture(prep,rawr);v0=int(ar('v')[ix]);y0=int(ar('y')[ix,0]);bill=int(ar('c')[ix,0]);pl=Plan(mix,bill,v0,y0);w,f,c=mix;n=np.zeros((3,9));n[v0-1,y0]=1;merr=0;checked=0
 for j in range(NQ):
  results=np.zeros((OO,3));pobs=np.zeros(OO)
  for o in range(1 if j==0 else 9 if j>=WHOLE else OO):
   ns=n.copy()
   if not j:ell=np.ones(len(w));ep=0
   elif j<WHOLE:ell=f[:,j-1,o];ep=c[:,j-1,o]
   else:
    v=j-WHOLE;ell=(K*f[:,LOCAL+v,o]+n[v,o])/(K+n[v].sum());ep=c[:,j-1,o];ns[v,o]+=1
   pobs[o]=w@ell
   for v in range(3):
    dist=(K*f[:,LOCAL+v,:9]+ns[v])/(K+ns[v].sum());vv=0
    for y in range(9):
     later=ns[v].copy();later[y]+=1;future=(K*f[:,LOCAL+v,:9]+later)/(K+later.sum());post=w*ell*dist[:,y];signed=post@(future@U)
     score=(post*(1-(bill+ep+c[:,LOCAL+v,y])/128))@(future@U);merr=max(merr,abs(signed-pl.net[j,o,v,y]),abs(score-pl.area[j,o,v,y]));vv+=score if signed>0 else 0;checked+=1
    results[o,v]=vv
  merr=max(merr,abs(results.max(1).sum()-pl.score[j]),np.max(abs(pl.mass[j]-pobs)))
 assert merr<1e-10;out=dict(development_case=ix,hypothetical_receipt_nomination_outcomes=checked,max_abs_error=float(merr),independent_check=dig(__import__('pathlib').Path(__file__)));wr0=__import__('data439').wr;wr0(H/'value_check.json',out);print(out,flush=True)
if __name__=='__main__':main()

