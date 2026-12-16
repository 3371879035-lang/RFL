"""Read independently adjudicated matching receipts to distinguish not-delivered, not-sufficient, and not-transferable.
The maximum among paid alternatives is solely a diagnostic upper bound for that finite menu, never an agent decision."""
from prepare399 import P,j,write
from collections import Counter,defaultdict
from pathlib import Path
import argparse
def u(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);r=P/ap.parse_args().run;g0=j(r/'readout/all.json');C=j(r/'start.json')['cfg'];M=defaultdict(Counter);ss={};examples={}
 for i in C['sources']:
  m=defaultdict(Counter)
  for pan in range(C['blind_waves']):
   d=r/str(i)/f'{pan:03}_blind'
   for k in ['U','T']:
    read=lambda a:j(d/(k+'_'+a+'.json'));po=read('pool');src=read('source_experiments');hy=read('hypotheses_before_cross');co=read('cross_facts');tar=read('settled')['cases'];ts=read('actual_target_actions')
    for ticket,ii,can,f,ans,outs in zip(hy['tickets'],hy['chosen'],hy['candidates'],co,tar,ts,strict=True):
     h=ticket['h'];t=ticket['t'];b=ans['target_ref']['bit'];gg=po['g'][t];scores=ans['target_scores'];keep=u(b,outs['keep']['z'],gg);gains={nm:u(b,row['z'],gg)-keep for nm,row in ans['extra_tested'].items()};best=max([0,scores['literal'],*gains.values()]);all1=max(best,scores['early_only'],scores['natural'])
     m[k+'/opportunity'].update(n=1,later_paid_better=int(best>0),after_help=int(scores['after']>0),after_harm=int(scores['after']<0),best_later_net=best,gap_to_tested=(best-scores['after']),paid_alternatives_better=int(all1>0),early_or_natural_only=int(all1>0 and best==0))
     if not ii:continue
     x=f['learned'];ids=src['profiles'][str(h)];poor=ids[str(ticket['bad'])]['z'];good=ids[str(ticket['good'])]['z'];assert x['evidence'][0]==u(src['refs'][str(h)]['bit'],x['f']['z'],gg)-u(src['refs'][str(h)]['bit'],poor,gg)
     if poor!=good:
      n=int(x['evidence'][3])+int(x['evidence'][4]);same=x['f']['z']==poor and x['r']['z']==good;sw=x['f']['z']==good and x['r']['z']==poor
      for cat in [str(n),'all']+(['delayed_'+str(n)] if ticket['delayed'] and ticket['gap']>0 else []):
       m[k+'/delivered/'+cat].update(n=1,both_stayed=int(same),both_swapped=int(sw),forward_exchanged=int(x['f']['z']==good),forward_stayed=int(x['f']['z']==poor),forward_neither=int(x['f']['z'] not in (poor,good)),positive_forward=int(x['evidence'][0]>0))
      if n==2 and same and k not in examples:examples[k]=dict(source=i,panel=pan,roots=[po['roots'][h],po['roots'][t]],time=can[ii['learned']]['t'],earlier=[ticket['bad'],ticket['good']],desired_and_reciprocal=[can[ii['learned']]['goal'],can[ii['learned']]['bad']],delivered=[x['f']['got'],x['r']['got']],original_terminal=[poor,good],crossed_terminal=[x['f']['z'],x['r']['z']])
     if x['evidence'][0]>0:
      target_real=ans['extra_tested']['learned'];v=gains['learned'];delivered=bool(target_real['fired'] and target_real['got']==can[ii['learned']]['goal'])
      for cat in ['all','delivered' if delivered else 'not_delivered']:
       m[k+'/transferred/'+cat].update(n=1,positive=int(v>0),negative=int(v<0),unchanged=int(v==0),net=v,adopted=int(outs['after']['fired']))
  ss[i]=dict(m)
  for code,c in m.items():M[code].update(c)
 for k in ['U','T']:assert M[k+'/opportunity']['n']==g0['metrics']['blind/'+k+'/access']['tickets'] and M[k+'/delivered/all']['n']==g0['metrics']['blind/'+k+'/cross/learned']['distinct']
 write(r/'identification.json',dict(metrics=dict(M),sources=ss,examples=examples));print({k:M[k+'/opportunity'] for k in ['U','T']})
if __name__=='__main__':main()
