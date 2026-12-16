from source426 import *
II,JJ=np.where(~np.eye(4,dtype=bool))
def unit(v):return v/v.sum()
def post(pr,tab,tau):
 t=pr[:,None,None]*tab**tau;return t/t.sum(axis=0,keepdims=True)
def gates(pr,tab,ok,tau):
 p=post(pr,tab,tau);winner=p.argmax(0);ix,iy=np.mgrid[:3,:3];wh=np.minimum(winner,1);bf=tau*np.log(tab[wh,ix,iy]/tab[1-wh,ix,iy]);allowed=ok&(ix!=2)&(iy!=2)&(winner<2)&(p.max(0)>=.6)&(bf>=np.log(2));return p,winner,allowed
def routes(card,tau,beta,kap):
 pr=np.asarray(card['pr']);L=np.asarray(card['L']);u=np.asarray(card['u']);m=kap*card['m']/(kap+2);p,w,g=gates(pr,L,card['can'],tau);shift=np.einsum('hxy,h->xy',p-pr[:,None,None],u);reverse=np.asarray(L)[[1,0,2]];rev,_,gr=gates(pr,reverse,card['can'],tau);revshift=np.einsum('hxy,h->xy',rev-pr[:,None,None],u)
 return dict(p=p,winner=w,gate=g,shift=shift,direct=m,value=m+beta*g*shift,swapped=m+beta*gr*revshift)
class Forecaster:
 def __init__(self):
  o=P26/'fit';self.meta=read(o/'library.json');assert self.meta['bank']==sha(o/'historical.npz');self.rules=self.meta['rules'];self.__dict__.update(dict(np.load(o/'historical.npz')));self.norm=np.sum(self.emb**2,1)
 def issue(self,e,j,k4,q,k5,x5,m):
  dist=np.maximum(0,self.norm-2*(self.emb@e)+e@e);ix=np.argpartition(dist,255)[:256];vv=np.exp(-dist[ix]/max(1e-5,dist[ix].max()));raw=self.O[ix];k4m=raw[:,:4,j]==k4;cap=[];Z=(DU[raw[:,4:,q]]!=0).astype(int)*3;y=self.Y[ix,q]
  for ki,r in enumerate(self.rules):
   if r['q']!=q:continue
   e5=int(event(x5,r));k5m=(raw[:,:4,q]==k5)&(self.mid[ix,ki]==e5);joint=(k4m.sum(1)*k5m.sum(1)-(k4m&k5m).sum(1))/12;rate=(np.average(joint,weights=vv)*256+1)/280;a=vv*(4*joint+2*rate)/6;a=a*a.sum()/max(a@a,1e-15)
   h=self.H[ix,ki];v=self.late[ix,ki]+Z;cells=v[:,II]*6+v[:,JJ]+36*h[:,None];w=np.broadcast_to((a/12)[:,None],cells.shape);hz=np.bincount(cells.ravel(),weights=w.ravel(),minlength=108).reshape(3,6,6);n=hz.sum((1,2));prior=unit(n+.5);pool=(hz.sum(0)+.25/36)/(n.sum()+.25);p=(hz+2*pool)/(n+2)[:,None,None];tt=p[:,:3,:3].sum((1,2));L=p[:,:3,:3]/tt[:,None,None];pr=unit(prior*tt);marg=L.sum(2);yes=marg[:,0]/marg[:,:2].sum(1);u=(np.bincount(h,weights=y*a,minlength=3)+2*np.average(y,weights=a))/(n+2)
   eff=n*n/np.maximum(np.bincount(h,weights=a*a,minlength=3),1e-15);opposite=(yes[0]>.5)!=(yes[1]>.5);gap=abs(yes[0]-yes[1]);can=bool(min(eff[:2])>=8 and opposite and gap>=.15)
   score=float(gap**2*min(pr[:2])*min(1-marg[:2,2])*abs(u[0]-u[1]));pa=p.sum(2).reshape(3,2,3).sum(1)
   cap.append((can,score,dict(rule=ki,can=can,score=score,m=float(m),pr=pr.tolist(),prior=prior.tolist(),tieprob=tt.tolist(),L=L.tolist(),prior_first_process=pa.tolist(),u=u.tolist(),eff=eff.tolist(),yes_if_observed=yes.tolist(),visible_if_tie=(1-marg[:,2]).tolist(),e5=e5,mode_forecasts=marg.tolist())))
  return max(cap,key=lambda t:(t[0],t[1]))[2]
def action(card,k6,e6,k7,e7,settings,s_before):
 kap=settings['kappa'];tau=settings['tau'];beta=settings['beta'];z6=int(DU[k6]);z7=int(DU[k7]);old=(kap*card['m']+z6+z7)/(kap+2);full=sw=old;status='non_double_tie';winner=None;posterior=None
 if z6==z7==0:
  r=routes(card,tau,beta,kap);p=r['p'][:,e6,e7];win=int(r['winner'][e6,e7]);status=('no_distinct_forecast' if not card['can'] else 'missing_observation' if 2 in (e6,e7) else 'insufficient_evidence' if not r['gate'][e6,e7] else 'supports_H'+str(win+1));posterior=p.tolist()
  if r['gate'][e6,e7]:winner=win
  full=float(r['value'][e6,e7]);sw=float(r['swapped'][e6,e7])
 return dict(status=status,winner=winner,posterior=posterior,full=full,old=old,flipped=sw,ordinary_sum=int(s_before)+z6+z7,keep=dict(full=int(full>0),masked=int(old>0),ordinary=int(s_before+z6+z7>0),swapped=int(sw>0)))
