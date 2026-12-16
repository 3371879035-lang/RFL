"""Source-level paired deltas; the eight source controllers, not episodes or steps, are the comparison strata."""
from pathlib import Path
import csv,json
ep=Path(__file__).resolve().parent
def read(p):return json.loads((ep/p).read_bytes())
with (ep/'per_source.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['study','history','source','pair','opportunities','better','worse','net'])
 for i in range(8):
  s=read(f'run1/readout/{i}.json');t=read(f'run1/held_trajectory/{i}.json');fact=read(f'fact1/readout/{i}.json');menu=read(f'menu1/{i}/summary.json')
  for k in 'UT':
   for nm in ('ask>paired','ask>ordinary','ask/paired_net>reuse','ask/cur>own'):
    z=s['compares'][k+'/'+nm];w.writerow(['primary',k,i,nm,z['n'],z['better'],z['worse'],z['net']])
   z=s['policies'][f'blind/{k}/ask/selected'];w.writerow(['primary',k,i,'selected>own',z['n'],z['help'],z['hurt'],z['relative']])
   for nm in ('both>execution','both>request','early>late','early>own'):
    z=fact['compare'][k+'/'+nm];w.writerow(['fact',k,i,nm,z['n'],z['better'],z['worse'],z['net']])
   for mod in ('late','whole'):
    z=menu['comparison'][k+'/'+mod];w.writerow(['menu',k,i,'expanded>old_'+mod,z['n'],z['better'],z['worse'],z['net']])
