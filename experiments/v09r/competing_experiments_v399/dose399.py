"""Common held-out tasks and common reserved repair across duration snapshots. Reuse only actual reset-branch receipts."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from prepare399 import P,j,write,signature
from policy399 import Investigator,torch,np,norm
import json,gzip,argparse
VAL=np.arange(-2,3)
def u(b,z,g):return -1 if b&~z else int(bool(z&~b&g))
def src(arg):
 i,r,C=arg;home=r/str(i);torch.set_num_threads(1);M=defaultdict(Counter);examples={};tags=[s for s in ('initial','minute_10','minute_20','last') if (home/(s+'.pt')).is_file()]
 for k in ['U','T']:
  models={s:Investigator(home/(s+'.pt'),k) for s in tags}
  for pan in range(C['blind_panels']):
   d=home/f'{pan:03}_blind';get=lambda n:j(d/(k+'_'+n+'.json'));z=dict(np.load(d/(k+'_receipt.npz')));cs=get('source_facts')['chosen'];physical=get('raw_grade_and_next_learning')['full'];st=get('competing_before_test');first=get('one_probe_predictions');savednom=get('complete_nominations');raw={}
   with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
    for l in f:
     h0=json.loads(l)
     if h0[0]=='finish' and h0[2]==k:raw[h0[1]]=(h0[3],h0[4],h0[5],h0[6],*signature(h0[7]),len(h0[7]))
   for c,actual,opred,snom in zip(cs,st,first,savednom,strict=True):
    h,t=c['h'],c['t'];x=z['x'][h];n=int(z['nat'][h]);g=int(z['g'][h]);b=c['B']['bit'];base=c['C']['bit'];rt=int(z['root'][h]);old=None
    def getpaid(a):
     rr=physical[str(h)][str(a)];hh,rrt,ac,bit,did,nx,steps=raw[rr['id']];assert (hh,rrt,ac,bit,steps)==(h,rt,a,rr['bit'],rr['steps']);return bit,did,nx,steps
    nc,nd,nn,ns=getpaid(n);assert nc==base;common_r=[a for a in range(4) if a!=n][int(3*c['coin'][0])%3]
    for tag,agent in models.items():
     bank=agent.bank;s=agent.ask(x,n,g,b,base,c['coin'],True);assert s.r==common_r;rand=s.menu[int(c['coin'][1]*2)%2]['q'];hist=bank.delta(n,g,(b,base))[:,s.r];pr={};act={};exp={};follow=False
     for method,a0 in [('none',None),('active',s.q),('random',rand)]:
      w=norm(s.ws*s.prior)
      if a0 is not None:
       pbit,deliv,nextob,co=getpaid(a0);evt=agent.actual_event(a0,base,pbit,deliv,nextob,nn);w=norm(w*bank.obsL(n,a0,evt))
       if method=='active':follow=agent.followup(s,evt) is not None
      else:co=0
      prob=np.bincount(hist+2,weights=w,minlength=5);mu=prob@VAL;pr[method]=prob;exp[method]=mu;act[method]=s.r if mu>0 else n;M[k+'/'+tag+'/'+method].update(probes=int(a0 is not None),probe_steps=co)
     # Adjudicate the reserved action only after all nominees have been computed.
     out=u(b,getpaid(s.r)[0],g)-u(b,base,g);loss={m:float(((p-np.eye(5)[out+2])**2).sum()) for m,p in pr.items()}
     for m,ac in act.items():
      y=out if ac==s.r else 0;M[k+'/'+tag+'/'+m].update(n=1,utility=y,help=int(y>0),harm=int(y<0),opportunity=int(out>0),abstain=int(ac==n),loss=loss[m],prediction=float(exp[m]),result=out)
     def cmp(m,x,y):
      dx=out*(int(act[x]==s.r)-int(act[y]==s.r));M[k+'/'+tag+'/'+m].update(n=1,changed=int(act[x]!=act[y]),net=dx,help=int(dx>0),harm=int(dx<0),loss_reduction=loss[y]-loss[x])
     cmp('answer_vs_none','active','none');cmp('choice_vs_random','active','random');M[k+'/'+tag+'/ask'].update(n=1,ask_not_random=int(s.q!=rand),would_follow=int(follow))
     if tag=='last' and c['why']=='scheduled':
      assert [s.r,s.q]==[actual['r'],actual['q']] and act['active']==snom['source']['active'] and np.allclose(pr['active'],opred['active']['S'][s.r],atol=1e-7)
     if old is not None:
      oq,oa,ol=old;sv=out*(int(act['active']==s.r)-int(oa==s.r));M[k+'/'+tag+'/vs_initial'].update(n=1,question_changed=int(s.q!=oq),action_changed=int(act['active']!=oa),net=sv,better=int(sv>0),worse=int(sv<0),loss_reduction=ol-loss['active'])
     if tag=='initial':old=(s.q,act['active'],loss['active'])
 return i,dict(M)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);r=P/ap.parse_args().run;C=j(r/'start.json')['cfg'];assert j(r/'exit.json')['complete'];res={};M=defaultdict(Counter)
 with ProcessPoolExecutor(max_workers=min(len(C['sources']),4)) as pool:
  for i,row in pool.map(src,[(i,r,C) for i in C['sources']]):
   res[i]=row
   for k,v in row.items():M[k].update(v)
 write(r/'dose.json',dict(sources=res,metrics=dict(M),new_native_paths=0,held_fitting_updates=0));print(len(res),list(M)[0])
if __name__=='__main__':main()
