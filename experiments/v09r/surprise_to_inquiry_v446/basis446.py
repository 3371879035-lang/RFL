from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;V445=HERE.parent/'reform_inquiry_v445';sys.path.insert(0,str(V445))
from native445b import *
from policy445 import LearnedSigned
from fit445 import AP
BASE=HERE
DE=7
KEYS=('pool','innovation','status','mislinked')
def memory(rec,p):
 E=np.zeros((4,DE));obs=np.arange(4)
 if rec is None:return E
 c=rec['context'];r=rec['after_whole'];d=rec['before_whole'];s,z=c['actual_process'];t=2*s+z;P=np.asarray(p);assert abs(P.sum()-1)<1e-8
 hd=np.asarray(c['hypothesis_process_forecasts']);a,b=c['antagonists'];v=c['nominee'];I=c['inc'];u=(obs==v).astype(float)-(obs==I);k=(obs==a).astype(float)-(obs==b);dj=np.eye(4)[t]-P
 E[:,0]=1;E[:,1]=2*int(r['retained'])-1;E[:,2]=u*(r['observed_delta']-d['predicted_delta'])/2;E[:,3]=u*(r['retained']-d['predicted_p_keep']);E[:,4]=k*(s-P[2:].sum());E[:,5]=k*(z-P[[1,3]].sum());E[:,6]=k*(dj@(hd[0]-hd[1]))
 return E
def free(co,atlas,ids):
 l=np.einsum('n,nqd->qd',co.wp,atlas.side[ids,0::2].mean(1));d=np.einsum('n,nqd->qd',co.wp,co.cc.mean);return l,d
def archive(i):
 o=BASE/'examples';meta=rd(V445/'forecast_feedback'/'summary.json')['shards'][i];p=V445/'forecast_feedback'/f'practice_{i}.jsonl.gz';assert dig(p)==meta['wrote'];records={}
 with gzip.open(p,'rb') as f:
  for row in f:
   r=json.loads(row);si,n,b=r['join'];assert si==i;records[n,b]=r
 raw=V445/'practice_b'/f'raw_{i}.jsonl.gz';assert dig(raw)==meta['source'];lib=Library();atlas=BothAtlas(lib);cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');rows=[];used=0
 with gzip.open(raw,'rb') as f:
  for line in f:
   if line.startswith(b'["future"'):continue
   ty,v=json.loads(line)
   if ty=='case':
    src=v;x=np.asarray(src['x']);at,cc,ids=atlas.lookup(x);prior=Expert(at,cfg['k']);mem=prior;out=[];n=len(rows)
   elif ty=='source':mem=mem.updated(v[1],v[2])
   elif ty=='carry':I=v[0];hb=mode(mem,prior,cfg['rho'],'active')
   elif ty=='branch':b=v;regular={};m=records.get((n,b));hfirst=None
   elif ty=='trial':
    tm,q,z,c,_=v;regular[tm,q]=(z,c)
    if tm==12 and q==COMMON:hfirst=hb.read(COMMON,z);co1=Composer(hfirst,I,c,cc)
    if tm==22 and q==COMMON:
     if m is None:
      cz,cp=regular[12,COMMON];oq,_,_=Splan(hfirst,I,cp);plan=sign_normal(hfirst,oq,I,cp,12,lambda tm,q:regular[tm,q]);hret=plan['h'];E=memory(None,None)
     else:
      hret=hfirst;E=memory(m,marg);used+=1
     hret=hret.read(fullq(I,vfirst),last);h2=hret.read(COMMON,z);co=Composer(h2,I2,c,cc);L,D=free(co,atlas,ids);out.append(dict(E=E,L0=L,D0=D,prior=co.adv))
   elif ty=='first_signed' and m is not None:
    q=co1.foreign(v['q']);s=Signed(co1,q,atlas,ids);tab=s.table(2,.5);marg=tab['p'];assert np.allclose(s.jh,m['context']['hypothesis_process_forecasts'])
   elif ty=='keep' and v[0]=='old_first':
    _,last,_,seal=v;I2,_,vfirst,_=seal
    if m is not None:assert m['after_whole']['public_code']==last and m['context']['nominee']==vfirst
   elif ty=='end':assert len(out)==2;rows.append(dict(rt=src['root'],**{k:np.asarray([f[k] for f in out]) for k in out[0]}))
 dp=V445/'practice_b'/f'data_{i}.npz';A={k:np.asarray([a[k] for a in rows]) for k in rows[0]}
 with np.load(dp) as f:assert np.array_equal(A['rt'],f['rt']) and np.allclose(A['prior'],f['prior'])
 assert used==len(records);p0=o/f'memory_{i}.npz';np.savez_compressed(p0,**A);return dict(i=i,records=used,n=len(rows),sha=dig(p0),old=dig(dp))
def main():
 o=BASE/'examples';o.mkdir();wr(o/'start.json',dict(utc=time.time(),source=dig(Path(__file__)),protocol=dig(BASE/'PROTOCOL.md'),old=dig(V445/'forecast_feedback'/'summary.json')))
 with ProcessPoolExecutor(8) as pp:rs=list(pp.map(archive,range(8)))
 wr(o/'done.json',dict(utc=time.time(),records=sum(r['records'] for r in rs),shards=rs));print(enc([r['records'] for r in rs]))
if __name__=='__main__':main()

