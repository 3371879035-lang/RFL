"""Replay the submitted inference program at each blind decision, without opening recipient outcome files."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from policy399 import Investigator,torch,np,j
from prepare399 import P,write
def one(arg):
 i,r,C=arg;torch.set_num_threads(1);cnt=Counter();maxerr=0.
 for k in ['U','T']:
  agent=Investigator(r/str(i)/'last.pt',k);cnt['states']+=1
  for z in range(C['blind_panels']):
   d=r/str(i)/f'{z:03}_blind';get=lambda n:j(d/(k+'_'+n+'.json'));s=get('source_facts')['chosen'];cards=get('competing_before_test');first=get('first_answers');p1=get('one_probe_predictions');fu=get('followup_before_second_test');nom=get('complete_nominations');xs=np.load(d/(k+'_receipt.npz'))
   for a,b,f,p,fw,nn in zip(s,cards,first,p1,fu,nom,strict=True):
    h,t=a['h'],a['t'];q=agent.ask(xs['x'][h],int(xs['nat'][h]),int(xs['g'][h]),a['B']['bit'],a['C']['bit'],a['coin'],a['why']=='scheduled');assert [q.r,q.q,q.other]==[b['r'],b['q'],b['other']];evt=f['events'][str(q.q)];nxt=agent.followup(q,evt);assert (nxt is not None)==fw['ask']
    for name,results in [('none',[]),('active',[(q.q,evt)]),('follow',[(q.q,evt)]+([(q.other,nn['second_event'])] if nxt is not None else []))]:
     act=agent.decide(q,xs['x'][t],results);assert (act['source'],act['target'],act['calibrated_target'])==(nn['source'][name],nn['target'][name],nn['target']['cal_'+name]);cnt['checked_decisions']+=3
     if name!='follow':
      diff=float(np.max(np.abs(act['detail']['T']-p[name]['T'])));maxerr=max(maxerr,diff);assert diff<1e-6
    cnt['pairs']+=1
 return i,dict(cnt),maxerr
def main():
 a=argparse.ArgumentParser();a.add_argument('--run',required=True);r=P/a.parse_args().run;C=j(r/'start.json')['cfg'];assert j(r/'exit.json')['complete'];t=Counter();peak=0.;src={}
 with ProcessPoolExecutor(max_workers=min(4,len(C['sources']))) as pool:
  for i,c,err in pool.map(one,[(i,r,C) for i in C['sources']]):t.update(c);peak=max(peak,err);src[i]=dict(counts=c,worst_absolute_probability_error=err)
 write(r/'policy_replay.json',dict(counts=t,per_source=src,worst_absolute_probability_error=peak,recipient_terminal_files_read=0));print(t,peak)
if __name__=='__main__':main()
