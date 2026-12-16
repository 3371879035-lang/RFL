from learner448 import *
import sys,time
NAMES=('basis','round_a','round_b')
def tensors(d,B):
 d=dict(d);d['nx']=tf((d['X']-B['mx'])/B['sx']);v=d['Y'].mean(1);d['yy']=tf(v-v.mean(1,keepdims=True));u,iv,n=np.unique(d['rt'],return_inverse=True,return_counts=True);d['rw']=tf(1/n[iv]);d['fit']=fitroot(d['rt']);return d
CO=np.asarray([relevant(q) for q in EDGE]);qsall=np.arange(6)
def task(net,d,ix,rng,dis):
 n=len(ix);p,m,h,cf,bt=net.heads(d['nx'][ix]);ar=np.arange(n);ii=torch.arange(n);y=d['yy'][ix]
 if dis:
  q=rng.integers(6,size=n);c=rng.integers(J,size=n);t1=rng.integers(8,size=n);t2=(t1+rng.integers(1,8,size=n))%8;s=d['Z'][ix,t1,q,c].astype(int);qe=np.asarray(EDGE)[rng.integers(4,size=n)];qe=np.where(q==qe,np.asarray(EDGE)[(np.argmax(qe[:,None]==np.asarray(EDGE),1)+1)%4],qe);ci=CO[np.argmax(qe[:,None]==np.asarray(EDGE),1),rng.integers(24,size=n)];se=d['Z'][ix,t2,qe,ci].astype(int)//3;fee=d['C'][ix,t1,q]
 else:
  q=d['q'][ix];c=d['c'][ix];s=d['s'][ix];qe=d['reserve'][ix];ci=CO[np.argmax(qe[:,None]==np.asarray(EDGE),1),rng.integers(24,size=n)];se=d['check'][ix,rng.integers(4,size=n),ci].astype(int)//3;fee=d['fee'][ix]
 idx=ti(np.stack((q*J+c,qe*J+ci),1));law=net.laws(h,idx).exp();L=law[:,0];H=law[:,1].reshape(n,K,6,3).sum(-1);ls=L[ii,:,ti(s)].clamp_min(1e-12).log();wp=(p.clamp_min(1e-12).log()+bt[ii,ti(q),None]*ls).softmax(-1);pr1=torch.einsum('bk,bks->bs',p,L);other=torch.einsum('bk,bks->bs',wp,H);pred0=torch.einsum('bk,bka->ba',p,m);pred1=torch.einsum('bk,bka->ba',wp,m)
 value=((pred1-y)**2).mean(1);before=((pred0-y)**2).mean(1);goal=F.one_hot(ti(se),6).float();bs=((other-goal)**2).sum(1);lp=-other[ii,ti(se)].clamp_min(1e-10).log();lr=-pr1[ii,ti(s)].clamp_min(1e-10).log()
 loss=.45*lr+lp+.6*bs+24*value+8*before+2*((cf[ii,ti(q)]-tf(fee))/64)**2
 if dis:
  k=ti(d['idx'][ix]);loss=loss+.7*(-p[ii,k].clamp_min(1e-10).log())+24*((m[ii,k]-y)**2).mean(1)+.4*(-ls[ii,k])
 w=d['rw'][ix];return (w@loss)/w.sum(),torch.stack((bs,lp,value,before,lr),1),w
def evaluate(net,sources):
 x=np.zeros(5);total=0;rng=np.random.default_rng(4487283);net.eval()
 with torch.no_grad():
  for d,di in sources:
   v=np.where(~d['fit'])[0]
   for rep in range(3):
    for si in range(0,len(v),256):
     ids=v[si:si+256];_,stats,w=task(net,d,ids,rng,di);x+=(stats*w[:,None]).sum(0).numpy();total+=float(w.sum())
 return (x/total).tolist()
def main(stage):
 o=ROOT/NAMES[stage];o.mkdir();tt=time.time();phases=['discover','active_a','active_b'][:stage+1];wr(o/'start.json',dict(utc=tt,phases=phases,inputs={ph:dig(ROOT/ph/'done.json') for ph in phases},source={n:dig(ROOT/n) for n in ('learner448.py','fit448.py','MODEL.md','PROTOCOL.md')}))
 d=load_data('discover',('rt','branch','rules','X','F','Z','Y','C'));ok=fitroot(d['rt'])
 if stage==0:B,cl,diagnostic=dictionary(d,ok)
 else:
  old=ROOT/NAMES[stage-1];lock=rd(old/'lock.json');assert dig(old/'bank.npz')==lock['bank'] and dig(old/'model.pt')==lock['model']
  with np.load(old/'bank.npz') as f:B=dict(f)
  cl=labels(d['Z'],B);diagnostic=lock['dictionary']
 np.savez_compressed(o/'bank.npz',**B);d['idx']=cl;data=[(tensors(d,B),True)]
 for lab in phases[1:]:
  ac=load_data(lab,('rt','X','q','c','s','reserve','check','fee','Y'));data.append((tensors(ac,B),False))
 torch.manual_seed(4480722+stage);rng=np.random.default_rng(4481773+stage);model=Network(B)
 if stage:model.load_state_dict(torch.load(old/'model.pt',weights_only=True,map_location='cpu'))
 opt=torch.optim.AdamW(model.parameters(),lr=.0013 if not stage else .00055,weight_decay=.002);fitlist=[np.where(v['fit'])[0] for v,_ in data];hist=[];best=None;epochmax=40 if not stage else 24;steps=0
 for ep in range(1,epochmax+1):
  model.train();orders=[rng.permutation(ix) for ix in fitlist]
  # Every new training example seen per epoch; a paid discovery rehearsal and, at B, previous active experience stay in the same training loop.
  for t in range(0,max(map(len,orders)),160):
   opt.zero_grad();parts=[]
   for ix,(v,di) in zip(orders,data):
    cut=ix[t:t+160]
    if len(cut):loss,_,_=task(model,v,cut,rng,di);parts.append(loss)
   L=torch.stack(parts).mean();L.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step();steps+=1
  if ep in (2,4,8,12,16,20,24,32,40):
   trace=evaluate(model,data);score=trace[0]+.2*trace[1]+12*trace[2]+.05*trace[4];hist.append([ep,score,trace])
   if best is None or score<best[0]:best=(score,ep,{k:v.detach().clone() for k,v in model.state_dict().items()})
 model.load_state_dict(best[2]);torch.save(model.state_dict(),o/'model.pt');z=dict(stage=stage,utc=time.time(),seconds=time.time()-tt,phase_rows=[len(m['rt']) for m,_ in data],fit_roots=[int(len(set(m['rt'][m['fit']]))) for m,_ in data],held_roots=[int(len(set(m['rt'][~m['fit']]))) for m,_ in data],dictionary=diagnostic,parameters=sum(v.numel() for v in model.parameters()),model=dig(o/'model.pt'),bank=dig(o/'bank.npz'),epochs=epochmax,updates=steps,best_epoch=best[1],validation=hist);wr(o/'lock.json',z);print(enc({k:v for k,v in z.items() if k not in ('validation','dictionary','model','bank')}),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

