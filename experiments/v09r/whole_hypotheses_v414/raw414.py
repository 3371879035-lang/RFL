from common414 import *
from audit407 import reconstruct,uc
def load(dp):
 R={};M={};cnt=Counter()
 with gzip.open(dp/'native.jsonl.gz','rb') as f:
  for ix,line in enumerate(f):
   a=json.loads(line);k,stage,tag=a[:3]
   if tag in ('ref','episode','edit','whole'):
    sid=a[3];assert (k,sid) not in R;R[k,sid]=(a,ix);cnt.update(episodes=1,steps=steps(a))
    if tag=='ref':cnt['refs']+=1
    if tag=='edit':cnt['conditional_edits']+=1
    if tag=='whole':cnt['whole_programs']+=1
   elif tag in ('issue_B','teach414','first414','nominate414','respond414','lock414','endwave414'):
    assert (k,tag,a[3]) not in M;M[k,tag,a[3]]=(a,ix)
 return R,M,cnt
def steps(a):return len(a[6][8] if a[2]=='ref' else a[9] if a[2]=='episode' else a[12] if a[2]=='edit' else a[10])
def verify(R,k,r,tour,ps,t,lo,hi,stage):
 h=r['h'];g=r['g'];b,ib=R[k,tour['ids'][0]];rf,ir=R[k,tour['ids'][1]];assert b[2]=='episode' and rf[2]=='ref' and b[4:6]==rf[4:6]==[h,t] and b[1]==rf[1]==stage and lo<ib<ir<hi
 assert set(tour['ids'][2])==set(tour['y'])==set(tour['fire']);d={}
 for jj,sid in tour['ids'][2].items():
  j=int(jj);e,ie=R[k,sid];assert ir<ie<hi and e[1]==stage and e[4:6]==[h,t] and b[6]==e[6];p=ps[j];rules=[r['opts'][a] for a in p]
  if len(p)==1:
   y=reconstruct(b,rf,e,rules[0],g);hits=[rules[0][0]] if e[10] else []
  else:
   assert e[2]=='whole' and e[7]==rules;tr=e[10];base=b[9];sub=e[11];checks=e[8];assert [tt for tt,_,_ in checks]==[tt for tt,_,_ in rules if tt<len(sub)]
   table={tt:(s,dst) for tt,s,dst in rules};hits=[]
   for tt,before,after in checks:
    s,dst=table[tt];assert after==(dst if s==before else before) and sub[tt]==after
    if before!=after:hits.append(tt)
   def vis(tr,tt):return [v[0][1:9] for v in tr[tt+1:tt+4]]
   def act(tr,tt):return [v[2] for v in tr[tt:tt+3]]
   sym=0 if not hits else 3 if any(vis(base,tt)!=vis(tr,tt) for tt in hits) else 2 if any(act(base,tt)!=act(tr,tt) for tt in hits) else 1
   y=[sym,uc(e[9],rf[6][7],g)-uc(b[8],rf[6][7],g),int(bool(e[9]&g))-int(bool(b[8]&g))]
   if not hits:assert tr==base and e[9]==b[8]
  assert y==tour['y'][jj] and hits==tour['fire'][jj];d[j]=steps(b)+steps(rf)+steps(e)
 return d
def worker(arg):
 i,out=arg;st=Counter();pc=Counter()
 for dp in sorted((out/'capture'/str(i)).glob('*_practice')):
  R,M,cn=load(dp);pc.update(cn)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    h=r['h'];a,ix=R[k,r['first'][0]];rf,ir=R[k,r['first'][1]];assert M[k,'issue_B',h][1]<ix<ir and a[4:6]==rf[4:6]==[h,-1] and bool(a[8]&r['g'])!=r['failed'];st.update(ordinary=1,failed=r['failed'])
    if 'q' not in r:assert (k,'teach414',h) not in M;continue
    log,il=M[k,'teach414',h];q=r['q'];menu=r['menu'];ps=programs(r['opts']);assert ir<il and log[4:]==[q,menu] and menu[:6]==list(range(6)) and len(set(menu))==len(menu)
    assert set(verify(R,k,r,r['first_test'],ps,0,il,10**13,'first'))=={q}
    for t,z in zip((1,2,4,5,6,7),r['teaching'],strict=True):assert set(verify(R,k,r,z,ps,t,il,10**13,'teaching'))==set(menu)
    st.update(eligible=1,compound_trials=(len(menu)-6)*6)
 return dict(i=i,counts=st,physical=pc)
if __name__=='__main__':
 out=H/sys.argv[1];head=read(out/'start.json');rr=read(out/'exit.json');assert rr['complete'] and all(sha(H/n)==v for n,v in head['sha'].items())
 with ProcessPoolExecutor(len(head['ids'])) as ex:rows=list(ex.map(worker,[(i,out) for i in head['ids']]))
 for a,b in zip(rows,rr['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(out/'audit.json',dict(complete=True,sources=rows));print([(a['i'],a['counts']) for a in rows])

