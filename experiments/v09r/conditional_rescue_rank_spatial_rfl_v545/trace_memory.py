from audit545 import *
from collections import defaultdict
def summarize(src):
 groups=defaultdict(list);tot=defaultdict(list);rows=[]
 for row in gz(Path(src)/'commit1.gz'):
  key=row['r'];q=row['old'];logs=row['warm'];cum=defaultdict(float)
  for k in range(5):
   coin,cl=[row[tag][k][1] for tag in ('keep','clear')]
   assert coin[0][:3]==cl[0][:3] and coin[0][0]==q
   old_wins=sum(t[0]==q and t[2]!=None and t[2][2] for t in logs[-10:])
   a,b=coin[1][0],cl[1][0]
   typ='same' if a==b else 'keep_holds' if a==q else 'clear_holds' if b==q else 'both_change'
   pair=loss(cl)-loss(coin)
   r=dict(root=key,block=k+1,seen=key%2,success=coin[0][2][2],past_wins=old_wins,choice=typ,net=pair)
   rows.append(r)
   for s in ['all',typ,'past_'+str(int(old_wins>0)),str(coin[0][2][2])+'_'+typ,'past_'+str(int(old_wins>0))+'_'+typ]:
    cum[s]+=pair;tot[s].append(pair)
   logs=logs+coin
  for s in cum:groups[s].append(cum[s])
 z=np.array(groups['all'])
 report={k:[len(tot[k]),int(sum(v))] for k,v in groups.items()}
 return dict(cells=report,overall=ci(z),max_loss=int(z.min()),max_gain=int(z.max()),trim5=int(np.sort(z)[5:-5].sum()),rows=rows)
res={}
for name,path in [('prior','../whitebox_base_rate_spatial_rfl_v544/dev'),('new','dev')]:
 res[name]=summarize(path);print(name,res[name]['cells'],res[name]['overall'],res[name]['trim5'])
with open('trace_memory.json','x') as f:json.dump(res,f)
