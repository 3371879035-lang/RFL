from questions446 import *
from factual446 import first
from repeat_fit446 import inputs_repeat,score
import repeat_world446 as fresh
TYPE=('ordinary','inquiry');MODES=('stop','always','learned','random','pay_ignore')
def job(i):
 o=BASE/'repeat_field';lib=Library();atlas=BothAtlas(lib);pol=Policy();gen=Bank();model=rd(BASE/'repeat_fit'/'lock.json')['model'];cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');ct=Counter();rows=[];rp=o/f'raw_{i}.jsonl.gz'
 with gzip.open(rp,'xt',encoding='utf8',compresslevel=1) as log:
  def note(k,v):log.write(enc([k,v])+'\n')
  for src,boards in fresh.newcases(i,'practice',o,ct):
   note('case',src);base,cc,ids,side,h,I,bill=initial(src,boards,lib,atlas,cfg,note,ct);paths=[];br=[]
   for b in (0,1):
    note('branch',b);d=Desk(boards[side^b],src,lib,base,note,ct);f,hf,E,co,oq,normal,cz,cp=first(d,src,atlas,cc,ids,h,I,pol);inc=f[0];r=src['r'];old=oldq(co,r,atlas,ids,normal,cz,pol);baseq=gen.make(0,E,co,r,atlas,ids,normal,cz,pol,(old,-1,np.zeros(5)));error=gen.make(1,E,co,r,atlas,ids,normal,cz,pol,baseq)
    ordinary,_=d.ordinary('ordinary',22,hf,inc,cp,oq);ask,_,_=probe(d,'inquiry',22,hf,inc,cp,oq,error[0]);items=[]
    for k,res in enumerate((ordinary,ask)):
     F,C,v,_=res;z=d.wholes[24,fullq(inc,v)][0];eligible=inc!=v and VAL[z]==0;A=0.;x=[]
     if eligible:
      p=d.board.raw(24);x=inputs_repeat(p,inc,v,F,co.adv,res);A=score(model,x)
     buy=bool(eligible and A>model['threshold'])
     # hh returns unsigned hash, reduced to a 32-bit uniform value for a common deterministic matched random control.
     coin=bool(eligible and (hh(f'repeat-rng446:{i}:{src["root"]}:{b}')%2**32)/2**32<model['fraction'])
     flags=[False,eligible,buy,coin,buy];note('signed_repeat',[b,k,inc,F,v,eligible,z,x,A,flags]);items.append([F,C,v,eligible,flags])
    paths.append([d,inc,items])
   for b,(d,inc,items) in enumerate(paths):
    arm=[]
    for k,(F,C,v,eligible,flags) in enumerate(items):
     dz=0;price=0
     if eligible:
      zz,price=d.get(38,fullq(inc,v));dz=int(sg(inc,v)*VAL[zz]);assert 0<price<128
     tag=v if dz>0 else inc if dz<0 else F;out=np.array([tag if go and j!=4 else F for j,go in enumerate(flags)]);fee=np.array([price*int(q) for q in flags]);note('sealed_deploy',[b,k,inc,F,v,dz,price,out,fee]);arm.append(dict(initial=F,nom=v,eligible=bool(eligible),C=C,before=inc,new=out,fee=fee,delta=dz))
    br.append(arm)
   Y=np.zeros((2,32,4));used=[]
   for b,(d,inc,items) in enumerate(paths):
    vs=tuple(sorted({inc,*[j[0] for j in items],*[j[2] for j in items]}));used.append(vs);Y[b,:,:]=np.nan
    for j in range(32):
     t=400+j;rf,ctrl=d.board.obs(t,vs);pf=d.board.raw(t);assert set(pf['ctrl'])==set(vs);note('app',[b,t,pf]);Y[b,j,list(vs)]=[effect(ctrl[v]['bit'],rf['bit'],src['g']) for v in vs];ct['app_tapes']+=1
   note('end',src['root']);rows.append(dict(rt=src['root'],y=Y,**{k:np.array([[a[k] for a in branch] for branch in br]) for k in br[0][0]}))
   if len(rows)%80==0:print('fresh-repeat',i,len(rows),flush=True)
 p=o/f'data_{i}.npz';np.savez_compressed(p,**{k:np.asarray([r[k] for r in rows]) for k in rows[0]});exit=dict(i=i,n=len(rows),ct=ct,data=dig(p),raw=dig(rp));wr(o/f'exit_{i}.json',exit);return exit
def main():
 o=BASE/'repeat_field';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),seed=fresh.SEED446,starts=fresh.START446,windows=fresh.WINDOW446,files={k:dig(BASE/k) for k in ('REPEAT.md','repeat_world446.py','repeat_fit446.py','repeat_field446.py','repeat_fit/lock.json','buyer/lock.json','generator/lock.json')}))
 with ProcessPoolExecutor(8) as ex:s=list(ex.map(job,range(8)))
 wr(o/'done.json',dict(utc=time.time(),shards=s));print(enc([v['n'] for v in s]))
if __name__=='__main__':main()

