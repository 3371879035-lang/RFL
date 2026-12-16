"""Recover only paired real discovery experiences AFTER the frozen factual model's input cutoff, each root once."""
from ground393 import *
from concurrent.futures import ProcessPoolExecutor
def source(i):
 torch.set_num_threads(1);p=P392/'run1';start=js(P392/'fact1/start.json')['through_waves'];stop=js(p/'train_end.json')['waves'];md=glob(i);Fs={k:load_f(i,k) for k in K};collect={k:[] for k in K};tally=Counter()
 for j in range(start,stop):
  d=p/str(i)/f'{j:03}_practice'
  if js(d/'result.json')['part']!='discover':continue
  o=arr(d/'before_scout.npz');paid=js(d/'fact_tickets.json');pf={tuple(kk):(ob,ss,ee) for kk,ob,ss,ee in gziprows(d/'public_receipts.jsonl.gz')};phys={tuple(kk):(bb,rc[4][2] if len(rc)>4 else -1,rc[4][1] if len(rc)>4 else -1) for kk,bb,tr,rc in gziprows(d/'native.jsonl.gz')}
  for k in K:
   t=k+'_';unique={}
   for arm in ('paired','ask'):
    for v in paid[k+'/'+arm]['paid']:
     if v['paired']:
      if v['root'] in unique:assert unique[v['root']]==v
      unique[v['root']]=v
   data=list(unique.values());n=len(data);ix=np.array([v['h'] for v in data],int);slot=o[t+'u'][ix];pre=o[t+'pre'][ix];role=o[t+'role'][ix];ab=o[t+'ab'][ix];g=o[t+'g'][ix];O=np.zeros((n,2,len(LIVE_NAMES)),np.float32);nm=np.zeros((n,2),int);bits=np.empty((n,2,4),np.int8);bs=np.array([v['B'] for v in data]);ids=o[t+'ids'][ix]
   for h,v in enumerate(data):
    kk=tuple(o[t+'ky'][ix[h]]);assert ids[h]==v['root'] and v['B']==phys[kk+(ab[h,0],-1)][0]
    for p0 in (0,1):
     key=kk+(ab[h,p0],);ob,ss,ee=pf[key];nm[h,p0]=ob[-1][9];O[h,p0]=livefeatures(ob[3],ob[4],ss[-1],ee[-1])
     for aa in range(4):
      bb,xx,sub=phys[key+(-1 if aa==nm[h,p0] else aa,)];assert sub==aa and bb==v['bn' if p0==slot[h] else 'bf'][aa];bits[h,p0,aa]=bb
   if not n:continue
   F=Fs[k];ch,oldfirst,px=earlier(F,pre,slot);features=[];base=[];menus=[]
   for p0 in (0,1):
    slots=np.full(n,p0);x,inc=extract(pre,O,np.ones((n,2),bool),nm,role,slots,*md[k]);xx,b,mm,_=view(F,x,g,inc,ch,oldfirst,slots);features.append(xx);base.append(b);menus.append(mm)
   collect[k].append(dict(ids=ids,px=px,g=g,u=slot,first=oldfirst,xx=np.stack(features,1),base=np.stack(base,1),menu=np.stack(menus,1),B=bs,bits=bits))
 z={k:cat(collect[k]) for k in K};assert all(len(np.unique(v['ids']))==len(v['ids']) for v in z.values());out=H/'memory'/f'{i}.npz';npz(out,**{k+'_'+key:v for k,s in z.items() for key,v in s.items()});return dict(source=i,n={k:len(s['ids']) for k,s in z.items()},start=start,stop=stop,sha256=filehash(out))
def main():
 (H/'memory').mkdir()
 with ProcessPoolExecutor(max_workers=6) as p:r=list(p.map(source,range(8)))
 put(H/'memory/index.json',dict(rows=r,provenance='V392 paid discovery only after first 600 s. Reconstructed from native physical requests, previous frozen V392F factual policy. No trial, old blind, jury, or new evaluation.'))
if __name__=='__main__':main()
