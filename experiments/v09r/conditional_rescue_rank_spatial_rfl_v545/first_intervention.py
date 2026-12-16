"""Post-stop paired intervention. Force the FIRST decision to keep old only in replay; no policy input from the future or from clear."""
import history_probe as hp
from history_probe import *
old_block=block
def replay(row):
 c=W.context(row['r']);o=W.incumbent(c);w=hp.nets,hp.cfg
 M,q,tr,_=old_block(c,0,o,[],0,'r',w)
 assert tuple(row['old'])==q
 records=[]
 for b in range(1,6):
  keep=row['keep'][b-1][1];clear=row['clear'][b-1][1]
  if keep[1][0]!=list(q):
   calls=[0]
   def force(*args,**kwargs):
    calls[0]+=1
    return q if calls[0]==1 else choose(*args,**kwargs)
   sp.choose=force
   _,_,alt,_=old_block(c,b*10000,q,M,b,'r',w)
   sp.choose=choose
   assert alt[1][0]==q
   records.append(dict(b=b,clear_holds=clear[1][0]==list(q),first=keep[0][2][2],wins=sum(x==q and v['y'][2] for x,v,*_ in M),net=loss(keep)-loss(alt),factual=loss(keep),clear=loss(clear)))
  M,_,live,_=old_block(c,b*10000,q,M,b,'r',w)
  assert json.loads(json.dumps([z[:3] for z in live]))==[z[:3] for z in keep]
 return records
if __name__=='__main__':
 res={}
 for tag,path in [('prior','../whitebox_base_rate_spatial_rfl_v544/dev'),('new','dev')]:
  with Pool(10,initializer=init_probe,initargs=(path,)) as p:
   rows=list(p.map(replay,readlog(Path(path)/'commit1.gz'),chunksize=2))
  res[tag]={'rows':rows}
  for g,ok in [('all',lambda v:True),('clear_holds',lambda v:v['clear_holds']),('clear_holds_no_win',lambda v:v['clear_holds'] and not v['wins']),('both_change',lambda v:not v['clear_holds'])]:
   vals=[sum(v['net'] for v in row if ok(v)) for row in rows]
   res[tag][g]=ci(vals);print(tag,g,res[tag][g])
 put('first_intervention.json',res)

