from learn433 import *
import gzip
from collections import defaultdict,Counter
O=HERE/'live1';AR=('choice','masked','ordinary');K=(0,1,2,4,8,16)
def count_disk(fd,ids):
 sums=defaultdict(list);want={}
 for u,records in ids.items():
  wave=int(u.split(':')[0])
  for t,z in enumerate(records['held'][:16]):
   for sid in (z[0],z[1],*z[2].values()):want[wave,sid]=(u,t)
 with gzip.open(fd/'future.jsonl.gz','rb') as f:
  for line in f:
   if not line.startswith(b'["n",'):continue
   _,wave,a=json.loads(line)
   if a[2] not in ('episode','ref','edit','whole') or (wave,a[3]) not in want:continue
   u,t=want[wave,a[3]];sums[u,t].append(len(a[6][8] if a[2]=='ref' else a[9] if a[2]=='episode' else a[12] if a[2]=='edit' else a[10]))
 return {u:np.r_[0,np.cumsum([sum(sums[u,t]) for t in range(16)])].astype(int) for u in ids if all(len(sums[u,t])==4 for t in range(16))}
def main():
 ft=read(HERE/'fit'/'done.json');net=Deploy(HERE/'fit'/ft['selected']['file']);rows=defaultdict(list);byroot={}
 for i in range(8):
  with gzip.open(O/f'verified_{i}.json.gz','rb') as f:rr=json.load(f)
  groups=defaultdict(list)
  for r in rr:
   if r['sv']==1:groups[r['k'],r['w']].append(r)
  for (k,w),rs in groups.items():
   fd=O/'capture'/str(i)/f'window_{w}_{k}';es={e['u']:e for e in read(fd/'prefix.json')['eligible']};rec=read(fd/'observation.json')['runs'];cost=count_disk(fd,{r['u']:rec[r['u']] for r in rs});assert len(cost)==len(rs)
   for r in rs:
    u=r['u'];e=es[u];cs=np.asarray(r['counts'])+np.column_stack((np.ones(2,int),r['observed']));pp=net.mix(np.array(e['x'],'f4'));z=5*(r['observed'][0]+2)+r['observed'][1]+2;lw=np.log(pp)+np.log(net.T[:,z]);lc=lw.copy();v=r['views']['choice'];m=v['read']['event']
    if m!=3:lc+=np.log(net.L[:,z,v['j'],m])
    held=np.asarray(r['held']);ys=np.concatenate((np.zeros((16,1,3),int),held[16:]),1).sum(0);ds={}
    for t in range(17):
     if t in K:
      v0=soft(lw)@net.val;v1=soft(lc)@net.val;acts=dict(masked=int(np.argmax(np.r_[0,v0])),choice=int(np.argmax(np.r_[0,v1])),ordinary=int(np.argmax(np.r_[0,cs[:,1]/cs[:,0]])))
      if t==0:
       assert all(acts[s]==r['acts'][s] for s in AR);base=acts.copy()
      ds[str(t)]=dict(acts=acts,cost=int(cost[u][t]))
      for s,a in acts.items():rows[t,s].append([*ys[a],cost[u][t],a,ys[a,0]-ys[base[s],0],int(a!=base[s])])
     if t<16:
      deltas=held[t,:,0];o=int(5*(deltas[0]+2)+deltas[1]+2);lw+=np.log(net.T[:,o]);lc+=np.log(net.T[:,o]);cs+=np.column_stack((np.ones(2,int),deltas))
    byroot[str(r['root'])]=dict(case=[r['i'],r['k'],r['w'],r['u']],decision=ds,last_16=ys.tolist())
 n=len(byroot);assert n==len(rows[0,'choice']);tab={}
 for t in K:
  per={}
  for s in AR:
   v=np.array(rows[t,s]);changed=v[:,6]==1;d=v[changed,5];per[s]=dict(net=float(v[:,0].mean()/16),goal=float(v[:,1].mean()/16),collateral=float(v[:,2].mean()/16),cost=int(v[:,3].sum()),changed=int(changed.sum()),win_loss_equal=[int((d>0).sum()),int((d<0).sum()),int((d==0).sum())],actions=np.bincount(v[:,4],minlength=3).tolist())
  tab[str(t)]=per
 write(HERE/'followup.json',dict(secondary=True,roots=n,order='earliest new probes, same last16 all budgets',not_new_onsite_execution=True,table=tab,byroot=byroot,code=sha(Path(__file__)),protocol=sha(HERE/'FOLLOWUP_PROTOCOL.md')))
if __name__=='__main__':main()
