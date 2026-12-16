"""Post-result descriptive check. No thresholds chosen, refit or trials."""
from report_b import *
def main():
 out=B/'exam1';xs=[]
 for w in read(out/'audit.json')['workers']:
  with gzip.open(out/'stored'/f"{w['i']}.json.gz",'rt',encoding='utf8') as f:xs+=json.load(f)
 rows={}
 for g in ('open','supported'):
  strata=[x for x in xs if (x['initial']<0)==(g=='open')];sgs={}
  for sg in sorted({x['cf'][1] for x in strata}):
   cell=[x for x in strata if x['cf'][1]==sg];part={}
   for name,test in [('all',lambda x:True),('changed',lambda x:x['locks']['read']!=x['locks']['hidden']),('newly_adopted_vs_hidden',lambda x:x['locks']['hidden']==-1 and x['locks']['read']>=0),('both_adopt',lambda x:x['locks']['read']>=0 and x['locks']['hidden']==x['locks']['read'])]:
    rr=[x for x in cell if test(x)]
    if not rr:continue
    val=lambda x,j:0. if j<0 else x['U16'][x['targets'].index(j)]/16
    diff=np.array([val(x,x['locks']['read'])-val(x,x['locks']['hidden']) for x in rr]);target=np.array([x['U16'][x['nom']]/16 for x in rr]);a=np.array([x['vr'][x['nom']] for x in rr]);b=np.array([x['vh'][x['nom']] for x in rr]);hh=np.array([[(0 if x['locks']['read']<0 else x['halves'][side][x['targets'].index(x['locks']['read'])]/8)-(0 if x['locks']['hidden']<0 else x['halves'][side][x['targets'].index(x['locks']['hidden'])]/8) for side in (0,1)] for x in rr]);part[name]=dict(n=len(rr),prediction_mask_mean=float(b.mean()),prediction_read_mean=float(a.mean()),prediction_read_median=float(np.median(a)),shift_median=float(np.median(a-b)),tested_target_future_mean=float(target.mean()),paired_effect_mean=float(diff.mean()),paired_effect_sum=float(diff.sum()),better=int((diff>0).sum()),worse=int((diff<0).sum()),flat=int((diff==0).sum()),half_sums=hh.sum(0).tolist())
   sgs[str(sg)]=part
  rows[g]=sgs
 write(out/'neutral_diagnostic.json',rows);print('zero receipt / open / newly adopted:',rows['open']['0']['newly_adopted_vs_hidden']);print('zero receipt / all changes:',rows['open']['0']['changed'])
if __name__=='__main__':main()

