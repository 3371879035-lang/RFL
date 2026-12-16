from shared415 import *
by={}
for f in (ROOT/'blind1'/'capture').glob('*/*_blind/*_cases.json'):
 for r in read(f):
  if 'q' not in r:continue
  def u(n):
   k=r['lock'][n];return sum(z['y'][str(k)][1] for z in r['held'])/8 if k>=0 else 0.
  row=by.setdefault(r['rt'],[]);row.append([u('read')-u('book'),u('short')-u('sbook'),u('read')-u('short')])
M=np.array([np.mean(v,0) for v in by.values()]);res=dict(n_keys=len(by),contrasts=['long_read_minus_book','short_read_minus_book','long_read_minus_short_read'],equally_weight_start_key=M.mean(0).tolist(),positive_keys=(M>0).sum(0).tolist(),negative_keys=(M<0).sum(0).tolist(),zero_keys=(M==0).sum(0).tolist());dump(ROOT/'blind1'/'key_sensitivity.json',res);print(res)

