"""Chronological hard-budget replay of sealed real bills. No look-ahead skipping, no new simulator or learning."""
from model454 import *
import sys
def run(o):
    arms=[0,1,4,7,8];out={};windows=0;total=0
    for d in sorted(o.glob('field_[0-9][0-9][0-9]')):
        for f in sorted(d.glob('data_*.npz')):
            with np.load(f,allow_pickle=False) as z:
                if not z.files:continue
                ps=z['policy'];fy=z['Y'].mean(-1);F=z['F'];n=len(F);windows+=1;total+=n
                for per in (84,168,252):
                    for j in arms:
                        lim=n*per;cost=ps[:,j,4].astype(int);cumulative=cost.cumsum()
                        num=int(np.searchsorted(cumulative,lim,side='right'));val=fy[:num,j]
                        key=f'{per}:{ARMS[j]}';s=out.setdefault(key,Counter());s['streams']+=1;s['opportunities']+=n;s['budget']+=lim
                        s['completed']+=num;s['partial_last_case']+=int(num<n and (lim-(int(cumulative[num-1]) if num else 0))>0)
                        s['spent_including_partial']+=min(int(cumulative[-1]),lim);s['adopted']+=int((ps[:num,j,2]!=F[:num]).sum());s['improved']+=int((val>0).sum());s['worse']+=int((val<0).sum());s['sum_increment']+=float(val.sum())
    for v in out.values():v['per_offered_increment_x1000']=1000*v['sum_increment']/v['opportunities']
    ans=dict(streams=windows,opportunities=total,rows=out)
    (o/'shared_budget.json').write_text(p.enc(ans),encoding='utf8');print(p.enc(ans))
if __name__=='__main__':run(Path(sys.argv[1]))
