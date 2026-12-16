"""Evaluate the gain predicted when actually committing to a real alternative against same-first-program with no second intervention."""
import json,gzip
from pathlib import Path
from collections import defaultdict,Counter
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def main():
 r=P/'identity1';verified=j(r/'readout/all.json');M=defaultdict(Counter);C=j(r/'start.json')['cfg']
 for i in C['sources']:
  for panel in range(C['n_panels']):
   d=r/str(i)/f'{panel:03}_blind';raw={}
   for l in gzip.open(d/'action.jsonl.gz','rt',encoding='utf8'):
    if l.startswith('["finish",'):
     z=json.loads(l);raw[z[1],z[3]]=z
   for k in 'UT':
    for row in j(d/(k+'_rows.json')):
     base=raw[k,row['arms']['first_only']['id']];g=row['gain']
     for nm in ['live','identity','skip']:
      a=raw[k,row['arms'][nm]['id']];dc=a[7][-1];assert a[6]==base[6]
      if dc is None:assert a[9]==base[9];continue
      tm,req=dc;v=a[-1][-1][7];wait=a[-1][-1][8];assert v>max(0,wait)+1e-8;tf=next((ti for ti,(u,w) in enumerate(zip(a[9],base[9])) if u[2]!=w[2]),None);dy=g[nm]-g['first_only'];assert (tf is not None and tf>=tm) or (tf is None and a[9]==base[9] and dy==0);same=(req==base[9][tm][1]);assert not same or tf is None
      for tag in ['all','physical_change' if tf is not None else 'no_physical_change','actual_nondefault' if not same else 'same_request']:
       M[k+'/'+nm+'/'+tag].update(n=1,positive=int(dy>0),negative=int(dy<0),zero=int(dy==0),actual_sum=dy,pred_sum=v,different_executed=int(tf is not None),delayed=int(tf is not None and tf>tm),squared=(dy-v)**2)
 for k in 'UT':
  for nm in ['live','identity','skip']:
   v=M[k+'/'+nm+'/all'];assert v['n']==verified['metrics'][k+'/arm/'+nm]['commit'] and v['actual_sum']==verified['metrics'][k+'/arm/'+nm]['net']-verified['metrics'][k+'/arm/first_only']['net']
 out=r/'readout/committed_value.json'
 with out.open('x',encoding='utf8') as f:json.dump(dict(M),f,separators=(',',':'))
 for k in 'UT':
  z=M[k+'/identity/all'];print(k,z, 'mean_pred',z['pred_sum']/z['n'], 'mean_real', z['actual_sum']/z['n'])
if __name__=='__main__':main()

