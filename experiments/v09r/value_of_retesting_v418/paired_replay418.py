"""Descriptive, post-result compatibility replay of an older untouched test stream, no fit or rollout."""
from exam418 import *
from actor418 import DU
from adapter417 import make_public
def choice(v,j,inc):
 allowed=[-1]+([0] if inc else [])+[j];return max(allowed,key=lambda s:0. if s<0 else float(v[s]))
def worker(i):
 oldf=Q/'final_evidence_b'/'exam1';aud=read(oldf/'audit.json');w=next(w for w in aud['workers'] if w['i']==i);stored=oldf/'stored'/f'{i}.json.gz';assert sha(stored)==w['shard'];net=actor(False)
 with gzip.open(stored,'rt',encoding='utf8') as f:items={(r['w'],r['k'],r['h']):r for r in json.load(f)}
 out=[];cnt=Counter()
 for dp in sorted((oldf/'capture'/str(i)).glob('*_blind')):
  wave=int(dp.name.split('_')[0]);eps={}
  with gzip.open(dp/'native.jsonl.gz','rt',encoding='utf8') as f:
   for line in f:
    a=json.loads(line)
    if a[1:3]==['ordinary','episode']:eps[a[0],a[3]]=a[9]
  for k in 'UT':
   for r in read(dp/(k+'_rows.json')):
    if 'q' not in r:continue
    st=items[wave,k,r['h']];inc=int(r['base']>=0);tar=targets(r);cnt[f'all_{inc}']+=1;ask=r['probe_b'];p=ask['probe'];j=r['nom'];u=int(rec(r['cf'],tar[j])[1]);oldm=st['locks']['hidden'];oldr=st['locks']['read'];old_cross=(oldm<0 and oldr>=0 and u==0)
    cnt[f'all_original_neutral_new_{inc}']+=old_cross
    if p not in tar:continue
    cnt[f'whole_first_{inc}']+=1;du=int(rec(r['d'],p)[1]);o=entry(r['d'],p,'event')[ask['channel']]
    if du!=0:code={-2:0,-1:1,1:6,2:7}[du]
    elif o in (0,1):code=2+o
    elif o in (2,4):code=5
    else:continue
    # Selected channel + first signed terminal suffices; do not read other channels to select an answer.
    assert code==int(sym(np.r_[rec(r['d'],p),entry(r['d'],p,'event')[:8]]))
    c=make_public(eps[k,r['first'][0]],r);bun=net.prepare(c['root'],c['px'],c['stats'],inc);pi,L=bun;U=(L@DU)[0];q=pi[0]*L[0,:,tar.index(p),code];q/=q.sum();v=q@U;like=L[0,:,j,:][:,DU==u].sum(1);q2=q*like;q2/=q2.sum();v2=q2@U
    oldm=-1 if oldm<0 else tar.index(oldm);oldr=-1 if oldr<0 else tar.index(oldr);nm=choice(v,j,inc);nr=choice(v2,j,inc);ys=st['U16'];out.append((inc,u,oldm,oldr,nm,nr,ys,i))
 return dict(counts=dict(cnt),items=out)
def main():
 with ProcessPoolExecutor(8) as pp:ret=list(pp.map(worker,range(8)))
 cnt=Counter();xs=[]
 for a in ret:cnt.update(a['counts']);xs+=a['items']
 d={}
 for k,g in [('open',0),('supported',1)]:
  rows=[x for x in xs if x[0]==g]
  def val(x,a):return 0. if a<0 else x[6][a]/16
  def summ(rr):
   if not rr:return {'n':0}
   h={'n':len(rr)}
   for name,il,ir in [('V417b',2,3),('V418',4,5)]:
    cross=[x for x in rr if x[il]<0 and x[ir]>=0];q=[val(x,x[ir])-val(x,x[il]) for x in rr];v=[val(x,x[ir]) for x in cross];h[name]=dict(new_adopt=len(cross),adopt_better=sum(t>0 for t in v),adopt_worse=sum(t<0 for t in v),adopt_tie=sum(t==0 for t in v),actual_reading_gain=float(np.mean(q)),mean_action_value=float(np.mean([val(x,x[ir]) for x in rr])))
   return h
  d[k]=dict(all=summ(rows),neutral=summ([x for x in rows if x[1]==0]),nonzero=summ([x for x in rows if x[1]!=0]))
 dump(F/'exam1'/'paired_replay.json',dict(scope='post-result descriptive replay of earlier benchmark, same whole, first observables and signed final confirmation; no policy selection, new fitting or new simulation',coverage=dict(cnt),results=d));print(cnt,d['open']['neutral'])
if __name__=='__main__':main()

