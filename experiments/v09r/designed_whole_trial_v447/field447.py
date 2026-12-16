from world447 import *
from policy447 import Predictor, bysign
from history447 import Archive,export
ARMS=('stop','natural_once','natural_twice','random','designed','optional','same_paid_ignore','misread_natural','sign_only','boot','global_fixed','wrong_history','uniform_training')
def select(P,BP,r,fix,wrong,uniform):
 d=P['chosen'];return [-2,-1,0,r,d,d if P['extra'] else -1,d,d,d,BP['chosen'],fix,wrong,uniform]
def dec(mu,v):return v['V'] if mu>0 else v['inc'] if mu<0 else v['F']
def getpost_process(P,d,z):
 q=P['q1'][d,:,5*(z//5):5*(z//5+1)].sum(-1)*P['prior'];return q/q.sum()
def capture(i):
 o=ROOT/'blind';stuff=tools447();rng=np.random.default_rng(44785211+2099*i);net=Predictor('learned_model');old=Predictor('boot_model');uniformnet=Predictor('random_model');arc=Archive(o/'donors.npz');ct=Counter();raw=o/f'raw_{i}.jsonl.gz';rows=[]
 with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as ff:
  def note(k,v):ff.write(enc([k,v])+'\n')
  for src,boards in cases447(i,'blind',o,ct):
   note('case',src);pairs,sc=inherited(src,boards,stuff,note,ct);records=[];br=[[],[]]
   for b,(j,lan) in enumerate(pairs):
    for k,v in enumerate(lan):
     flag=v['g'];xx=v['X'];F=v['F'];V=v['V'];r=int(rng.integers(5));P=net.propose(xx,V==F) if flag else None;BP=old.propose(xx,V==F) if flag else None
     wrong=-2;idx=-1;UP=None
     if flag:
      alt=arc.alternatives(k,v);idx=int(rng.choice(alt)) if alt else -1;wrong=net.propose(arc.apply(idx,xx),V==F)['chosen'] if idx>=0 else P['chosen']
     UP=uniformnet.propose(xx,V==F) if flag else None;note('uniform_model_seal',[b,k,uniformnet.sign(UP) if flag else None]);note('yoked_history',[b,k,idx,wrong]);choices=select(P,BP,r,net.lock['global_design'],wrong,UP['chosen']) if flag else [-2]*len(ARMS)
     note('pre447',[b,k,choices,None if not flag else net.sign(P),None if not flag else old.sign(BP)]);records.append(dict(b=b,k=k,v=v,P=P,BP=BP,UP=UP,choices=choices,obs={}))
   # Finish planning every lane before purchasing any extra condition. Learning roles cannot inspect the other roles' tickets.
   for rec in records:
    b,k,v,P,BP,ch=[rec[z] for z in ('b','k','v','P','BP','choices')];j=pairs[b][0]
    if not v['g']:continue
    for d in sorted(set(t for t in ch if t>=0)):
     p=pairproof(j,stamp(50,d,src['r']),v['inc'],v['V']);u,s,c=feature(p,v['inc'],v['V'],src['r'],src['g']);z=net.symbol(u,s);assert z==old.symbol(u,s);note('extra447',[b,k,d,p]);rec['obs'][d]=(z,s,c)
    pre=[]
    for arm,d in enumerate(ch):
     if d>=0:
      z,s,c=rec['obs'][d];Q=BP if arm==9 else rec['UP'] if arm==12 else P;dd=0 if arm==7 else d;interim=Q['mu1'][dd,z];fn=bysign(Q['r2'][dd,z],Q['p1'][dd,:,z])
      if arm==6:interim=Q['uncond'];fn=bysign(Q['q1'][0],Q['prior'])
      pre.append([float(interim),fn])
     elif d==-1:pre.append([float(P['uncond']),bysign(P['q1'][0],P['prior'])])
     else:pre.append(None)
    note('before_natural447',[b,k,pre])
   for rec in records:
    b,k,v,P,BP,ch=[rec[z] for z in ('b','k','v','P','BP','choices')];j=pairs[b][0];I,V,F=v['inc'],v['V'],v['F'];w={l:[] for l in ('action','first_action','price','cA','cN','d','sA','sN','codeA','codeN','p0','p_process','pA','pN','separation','separation_process','pred_nonzero')}
    if v['g']:
     p=pairproof(j,70,I,V);uu,ds,cn=feature(p,I,V,src['r'],src['g']);zz=net.symbol(uu,ds);note('natural447',[b,k,p]);assert zz==old.symbol(uu,ds)
    for arm,d in enumerate(ch):
     F1=F;z=-1;zn=-1;sa=0;sn=0;cA=0;cN=0;sep=0.;sepK=0.;pnz=0.;prior=np.array([0.,0.,1.,0.,0.]) if not v['g'] else P['prior'];pp=pa=post=prior;final=F
     if d!=-2:
      Q=BP if arm==9 else rec['UP'] if arm==12 else P;prior=Q['prior'];pa=pp=prior;cN=cn;zn=zz;sn=ds
      if d==-1:post=Q['p1'][0,:,zz];final=dec(float(post@np.arange(-2,3)),v)
      else:
       z,sa,cA=rec['obs'][d];dd=0 if arm==7 else d;hs=bysign(Q['q1'][dd],prior);sep=float(.5*abs(hs[0]-hs[2]).sum());hk=hs.reshape(3,-1,5).sum(-1);sepK=float(.5*abs(hk[0]-hk[2]).sum());pnz=float(1-Q['marg'][dd,2::5].sum());pp=getpost_process(Q,dd,z);pa=Q['p1'][dd,:,z];post=Q['p2'][dd,z,:,zz];F1=dec(float(Q['mu1'][dd,z]),v);final=dec(float(Q['mu2'][dd,z,zz]),v)
       if arm==6:pp=pa=prior;F1=F;post=Q['p1'][0,:,zz];final=dec(float(post@np.arange(-2,3)),v)
       if arm==8:F1=dec(sa,v);final=dec(ds,v) if ds else F1
     for l,val in zip(w,(final,F1,cA+cN,cA,cN,d,sa,sn,z,zn,prior,pp,pa,post,sep,sepK,pnz)):w[l].append(val)
    note('sealed447',[b,k,w['action'],w['price'],w['first_action']]);br[b].append({**v,**{l:np.asarray(a) for l,a in w.items()}})
   Y=np.zeros((2,48,4),'i1')
   for b,(j,_) in enumerate(pairs):
    for h in range(48):
     t=410+h;rf,cc=j.obs(t,range(4));p=dict(t=t,ref=rf,ctrl=cc);note('future447',[b,p]);Y[b,h]=[effect(cc[v]['bit'],rf['bit'],src['g']) for v in range(4)];ct['future_tapes']+=1;ct['future_physical_steps']+=rf['steps']+sum(len(z['sub']) for z in cc.values())
   row={l:np.asarray([[u[l] for u in branch] for branch in br]) for l in br[0][0]};rows.append(dict(rt=src['root'],rules=src['r'],goal=src['g'],sourcebill=sc,Y=Y,**row));note('end',src['root'])
   if len(rows)%120==0:ff.flush();print('field',i,len(rows),flush=True)
 dp=o/f'data_{i}.npz';np.savez_compressed(dp,**{k:np.asarray([r[k] for r in rows]) for k in rows[0]});m=dict(i=i,n=len(rows),ct=ct,raw=dig(raw),npz=dig(dp));wr(o/f'exit_{i}.json',m);return m
def main():
 o=ROOT/'blind';o.mkdir();(o/'world').mkdir();export(o/'donors.npz');wr(o/'start.json',dict(utc=time.time(),seed=SEED447,roots=START447,windows=WINDOW447['blind'],files={k:dig(ROOT/k) for k in ('world447.py','field447.py','policy447.py','PROTOCOL.md','MODEL.md','MEASURES.md','history447.py','DOSE.md','random_model/lock.json','blind/donors.npz','boot_model/lock.json','learned_model/lock.json')}))
 with ProcessPoolExecutor(8) as ex:rows=list(ex.map(capture,range(8)))
 wr(o/'done.json',dict(utc=time.time(),shards=rows));print(enc([r['n'] for r in rows]),flush=True)
if __name__=='__main__':
 import subprocess
 for cmd,log in ((['dose_collect447.py'],'dose-practice-console.log'),(['dose_fit447.py','uniform'],'dose-fit-console.log')):
  with (ROOT/log).open('x',encoding='utf8') as f:subprocess.run([sys.executable,'-B','-u',*cmd],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 main()
