from audit405 import *
def main():
 run,out=[P/key for key in sys.argv[1:3]];cfg=j(run/'start.json');prefix=P/cfg['original_capture'];rec=P/cfg['prefix_recovery'];end=j(run/'exit.json');assert end['complete'];out.mkdir();seen=set();AD=[];AL=defaultdict(list);phys=Counter();screen=Counter();review_steps=Counter();reviews=Counter();byphase=defaultdict(Counter);nrows=Counter()
 folders=[]
 for ww in end['workers']:
  i=ww['source'];n=ww['prior_complete_waves'];nw=ww['training'];assert n==j(rec/f'{i}.json')['waves'];old=[prefix/str(i)/f'{w:03}_practice' for w in range(n)];new=[run/str(i)/f'{w:03}_practice' for w in range(n,nw)];test=sorted((run/str(i)).glob('*_blind'));assert len(test)==(1 if len(cfg['sources'])==1 else 8);folders+=old+new+test
 with gzip.open(out/'roots.jsonl.gz','xt',encoding='utf8',compresslevel=2) as f,ProcessPoolExecutor(6) as pool:
  for d,rows,ids,rev,ad,cc in pool.map(aud_panel,folders,chunksize=4):
   d=Path(d);nm='before_pause' if d.parents[1]==prefix else ('new_practice' if 'practice' in d.name else 'blind');phys.update(cc);byphase[nm].update(cc);nrows[nm]+=len(rows);screen.update(j(d/'usage.json')['screen']);assert len(set(ids))==len(ids) and not seen.intersection(ids);seen.update(ids);AD.extend(ad)
   for i,k,w,s,delta,diff,steps in rev:AL[i,k,s,w].append([delta,diff]);review_steps[s]+=steps;reviews[s]+=1
   for r in rows:f.write(enc(r)+'\n')
 last={}
 for i,k,w,s,tag,n,df,chg,ad,kept in AD:
  key=i,k,s;start=last.get(key,-1)+1;z=[a for j0 in range(start,w+1) for a in AL[i,k,s,j0]];assert len(z)==n and sum(a[0] for a in z)==chg and sum(a[1] for a in z)==df and (chg>0)==bool(ad);last[key]=w
 ext=Counter();sc=Counter()
 for ww in end['workers']:ext.update(ww['native']);sc.update(ww['screen'])
 assert ext==phys and sc==screen and len(set(reviews.values()))==1
 (out/'audit.json').write_text(enc(dict(roots=len(seen),root_phases=nrows,physical_phases=byphase,cost=phys,screen=screen,review_count=sum(reviews.values()),admissions=AD,review_steps=review_steps,review_num_per_group=reviews['feedback'],workers=end['workers'],wall=end['wall'])),encoding='utf8');print(nrows,phys)
if __name__=='__main__':main()

