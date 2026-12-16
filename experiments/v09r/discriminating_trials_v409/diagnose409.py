"""Post-result numerical diagnosis of the OLD released O1 choices. No missing alternative is imputed."""
from rotation409 import *
from stable409 import StableInquiry
def work(arg):
 out,i=arg;src=P/j(out/'start.json')['A'];banks={k:Bank.load(src/'models'/str(i)/(k+'.npz')) for k in 'UT'};ct=Counter();mx=0.
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  paths={}
  with gzip.open(dp/'native.jsonl.gz','rb') as f:
   for l in f:
    if b',"ordinary","episode",' in l:
     x=json.loads(l);paths[x[0],x[4]]=x[9]
  for k in 'UT':
   for r in j(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    a=StableInquiry(banks[k],paths[k,r['h']],r['g'],r['all']);q=r['q']['open_value'];l=r['q']['six_value'];new=int(a.gain.argmax());d=a.val[q]-a.val[l]
    assert q==int(a.val.argmax()) and l==int(a.val[:6].argmax()) and np.max(abs(np.array(r['val'])-a.val))<1e-12
    mx=max(mx,float(np.max(abs(a.val-a.s.prior.max()-a.gain))));v=lambda s:sum(w['y'][str(s)][1] for w in r['future'])/8 if s>=0 else 0.
    delta=v(r['keep']['open_value'])-v(r['keep']['six_value'])
    ct.update(n=1,old_out=int(q>=6),new_out=int(new>=6),oldout_newinside=int(q>=6 and new<6),oldoutside_tiny=int(q>=6 and d<1e-12),all_exact_zero=int(a.gain.max()==0),
              oldout_but_equal_value=int(q>=6 and a.gain.max()==a.gain[:6].max()),oldout_and_all_zero=int(q>=6 and a.gain.max()==0),newdiff=int(q!=new),
              oldout_strict=int(q>=6 and a.gain[q]>a.gain[:6].max()),newout_exact_strict=int(new>=6 and a.gain[new]>a.gain[:6].max()),
              tiny_oldgain=float(delta if q>=6 and d<1e-12 else 0),tiny_win=int(q>=6 and d<1e-12 and delta>0),tiny_loss=int(q>=6 and d<1e-12 and delta<0))
 return dict(i=i,counts=ct,max_error=mx)
def main():
 out=P/sys.argv[1];assert (out/'audited.json').exists();ids=j(out/'start.json')['sources']
 with ProcessPoolExecutor(min(3,len(ids))) as ex:rr=list(ex.map(work,[(out,i) for i in ids]))
 c=Counter()
 for r in rr:c.update(r['counts'])
 write(P/(out.name+'_numerical_diagnosis.json'),dict(sources=rr,counts=c,max_equivalence_error=max(z['max_error'] for z in rr),new_simulations=0));print(dict(c))
if __name__=='__main__':main()

