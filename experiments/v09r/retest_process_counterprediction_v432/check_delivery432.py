from delivery432 import *
def main():
 f=P32/'fit'/'model.json';h=read(f);assert h['net']==sha(P32/'fit'/'net.npz') and all(sha(P32/n)==hh for n,hh in h['code'].items())
 with np.load(P32/'data'/'D0.npz') as v:x=v['X'][0];oldj=int(v['meta'][0,-1])
 c=before_retest(x,ProcessNet(),h,oldj,0);mx=0.
 for nm,view in c['views'].items():
  for z in range(5):
   for m in range(4):
    raw=c['net_only_value'][z]+(view['p1'][z][m]-c['p1_by_z'][z])*c['value_per_belief_unit'][z];mx=max(mx,abs(raw-view['value'][z][m]));assert int(raw>0)==view['action'][z][m]
 assert mx<1e-12
 cnt=Counter();partial=0;files=0
 for p in (P32/'blind1'/'capture').glob('*/window_*/chronology.jsonl.gz'):
  files+=1
  with gzip.open(p,'rb') as z:
   try:
    for line in z:
     if line.startswith(b'["m",'):cnt[json.loads(line)[1]]+=1
   except EOFError:partial+=1
 o=dict(original_exit='ValueError: (5,4) times (5,)',old_capture_files=files,old_capture_truncated_streams=partial,old_markers=dict(cnt),hand_checked_cells=60,max_abs_error=mx,model=sha(f),net=h['net'],old_native=sha(P32/'native.log'),source=sha(P32/'delivery432.py'),check=sha(P32/'check_delivery432.py'));dump(P32/'correction_check.json',o);print(o)
if __name__=='__main__':main()
