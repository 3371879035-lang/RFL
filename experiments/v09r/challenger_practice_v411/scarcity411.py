"""After-freeze teaching-signal diagnosis from actually observed intervention branches, no new trials."""
from audit_native411 import independent_keep
from infra411 import P,read,dump,np,Counter,ProcessPoolExecutor
import sys
def worker(arg):
 i,out=arg;z=Counter()
 for d in sorted((out/'capture'/str(i)).glob('*_practice')):
  for k in 'UT':
   for r in read(d/(k+'_cases.json')):
    if 'credit' not in r:continue
    u=np.mean([[v['y'][str(j)][1] for j in range(6)] for v in r['future']],axis=0)
    pos=bool(max(u)>0);flat=bool(np.ptp(r['credit'])==0);z.update(eligible=1,flat=int(flat),differ=int(not flat),positive_available=int(pos),flat_and_positive_available=int(flat and pos))
    if not flat:continue
    if not u.any():z.update(all_mean_zero=1);continue
    z.update(unequal_followup_payoffs=1);q=r['q'];s=r['s'];o=r['first_test']['y'][str(q)][1];v=r['second_test']['y'][str(s)][1]
    ids=[[independent_keep(q,o,s,v,j,t['y'][str(j)][1]) for j in range(6)] for t in (r['third'],r['extra'])]
    unchanged=all(len(set(ix))==1 for ix in ids);offs=np.array([[u[j] if j>=0 else 0. for j in ix] for ix in ids])
    z.update(same_retention_each_branch=int(unchanged),different_retention_tied_per_branch=int(not unchanged and all(np.ptp(ys)==0 for ys in offs)),opposite_effects_cancelled=int(any(np.ptp(ys)>0 for ys in offs)))
    assert np.ptp(offs.mean(0))==0
    if pos:z.update(flat_pos_none_reached=int(not (offs>0).any()))
 return dict(i=i,counts=z)
def main():
 out=P/sys.argv[1];aud=read(out/'audited.json');ids=[x['i'] for x in aud['sources']]
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out) for i in ids]))
 tot=Counter()
 for row in rr:tot.update(row['counts'])
 assert tot['eligible']==tot['flat']+tot['differ'] and tot['flat']==tot['all_mean_zero']+tot['unequal_followup_payoffs'] and tot['unequal_followup_payoffs']==sum(tot[n] for n in ('same_retention_each_branch','different_retention_tied_per_branch','opposite_effects_cancelled'))
 assert tot['differ']==sum(x['counts']['choices_differ'] for x in aud['sources'])
 dump(out/'teaching_signal.json',dict(counts=tot,sources=rr,scope='Post-freeze descriptive account of actual finite teaching sample; not identification of irreparable failures.'));print(tot)
if __name__=='__main__':main()
