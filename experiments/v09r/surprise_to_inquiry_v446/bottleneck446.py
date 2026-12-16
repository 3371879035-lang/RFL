"""Exploratory after opening predictions and blind results: explain losses at whole confirmation. No model selection/refit."""
from questions446 import BASE,rd,wr,enc,np,json,gzip,Counter,ProcessPoolExecutor,VAL,sg
from native446b import ARMS
names=('innovation','paid_innovation','paid_pool')
def analyze(i):
 o=BASE/'blind';p=o/f'data_{i}.npz'
 with np.load(p) as f:d={k:f[k] for k in ('rt','first','route','levels','y','valid')}
 stats={k:Counter() for k in names};signed={k:{} for k in names}
 def note(c,key,v):c[key]=c.get(key,0)+int(v)
 n=-1
 with gzip.open(o/f'raw_{i}.jsonl.gz','rb') as g:
  for row in g:
   if row.startswith(b'["case"'):n+=1
   elif row.startswith(b'["branch"'):_,b=json.loads(row)
   elif row.startswith(b'["keep"'):
    _,(nm,z,_,out)=json.loads(row)
    if nm not in names:continue
    j=ARMS.index(nm);ys=d['y'][n,b];rr=d['route'][n,b];F,_,v,_=out;I=d['first'][n,b,0];O=rr[4,0];assert np.array_equal(rr[j],out)
    if d['levels'][n,b,j]==0:continue
    h=np.stack([ys[off::2].mean(0) for off in (0,1)]);betterO=np.all(h>h[:,int(O),None],axis=0);hi=bool(np.all(h[:,v]>h[:,I]));lo=bool(np.all(h[:,v]<h[:,I]));eq=bool(np.all(h[:,v]==h[:,I]));win=F==v;c=stats[nm];ds=sg(I,v)*int(VAL[z]);note(c,'opened',1);note(c,'any_stably_better_than_ordinary',betterO.any());note(c,'nominated_better_than_ordinary',betterO[v]);note(c,'final_better_than_ordinary',betterO[F])
    if betterO[v]:
     note(c,'both_nominee_and_final_better_than_ordinary',betterO[F]);note(c,'nominee_better_than_ordinary_but_reverted',F!=v)
    if v==I:continue
    label='better' if hi else 'worse' if lo else 'equal_both_means' if eq else 'mixed_or_tied';key=label+('_kept' if win else '_rejected');state=signed[nm].setdefault(key,Counter());note(state,'n',1);note(state,'whole_positive',ds>0);note(state,'whole_zero',ds==0);note(state,'whole_negative',ds<0);delta=ys[:,v].astype(int)-ys[:,I].astype(int);note(state,'future_tapes_same',sum(delta==0));note(state,'future_tapes_positive',sum(delta>0));note(state,'future_tapes_negative',sum(delta<0))
 return stats,signed
def main():
 with ProcessPoolExecutor(4) as pp:rs=list(pp.map(analyze,range(8)))
 st={k:sum((s[k] for s,_ in rs),Counter()) for k in names};parts={}
 for nm in names:
  states={k for _,s in rs for k in s[nm]};parts[nm]={k:sum((s[nm].get(k,Counter()) for _,s in rs),Counter()) for k in sorted(states)}
 wr(BASE/'bottleneck.json',dict(description='Post hoc mechanism readback only, no additional trials. Both alternating halves of 48 independent future tapes must be strictly better; not ground truth. Opportunity vs ordinary differs from direct candidate vs incumbent. Whole sign is externally observed realized effect on its paid single tape, NOT the probability-based keep rule.',opened_visits=st,actual_whole_sign_binned_by_future=parts));print(enc(st));print(enc(parts['paid_innovation']))
if __name__=='__main__':main()

