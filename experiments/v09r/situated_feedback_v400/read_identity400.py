"""Check new trajectories, action-vs-default identity, source checkpoints, original forecasts, material consequences."""
from pathlib import Path
import json,gzip,argparse
from collections import Counter,defaultdict
import numpy as np
from policy400 import Trained,prep,state,design,LIVE
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,z):
 with p.open('x',encoding='utf8') as f:json.dump(z,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def u(ref,y,g):return -1 if ref&~y else int(bool(y&~ref&g))
def work(r):
 C=j(r/'start.json')['cfg'];assert j(r/'exit.json')['complete'];out=r/'readout';out.mkdir();M=defaultdict(Counter);per={};E={};cost=Counter()
 for i in C['sources']:
  local=defaultdict(Counter);home=r/str(i);models={k:{m:Trained.load(P/'run2/portable'/str(i)/k,m).model for m in ('live','ordinary')} for k in 'UT'};seen={'U':set(),'T':set()}
  for pan in range(C['n_panels']):
   d=home/f'{pan:03}_blind';public=dict(np.load(d/'public_before.npz'));cc=Counter(j(d/'cost.json'));cost.update(cc);raw={};refs={};beg={};issue={};tally=Counter()
   for fname in ['reference','action']:
    with gzip.open(d/(fname+'.jsonl.gz'),'rt',encoding='utf8') as f:
     for l in f:
      z=json.loads(l)
      if fname=='reference':
       if z[0]=='finished':
        _,sid,k,h,rt,tag,buf,end,tr,req,did=z;refs[k,sid]=(h,rt,end);tally.update(reference=1,reference_steps=len(tr))
       continue
      name,k,stage=z[:3]
      if name=='phase':continue
      assert stage=='frozen_whole'
      if name=='program':
       h,rt,tag,mode,e,static=z[3:];assert static is None and tag==mode;beg[k,h,tag]=(rt,e)
      elif name=='issue':
       h,tag,tm,o,a=z[3:];issue[k,h,tag]=(tm,o,a)
      elif name=='finish':
       sid,h,rt,e,pack,end,tr,req,cards=z[3:];_,nm,mode,dc=pack;assert beg.pop((k,h,nm))==(rt,e);assert len(tr)==len(req) and req[4]==e and all(req[t]==(dc[1] if dc and dc[0]==t else tr[t][1]) for t in range(5,len(req)))
       if dc:
        tm,o,a=issue.pop((k,h,nm));assert [tm,a]==dc and o==tr[tm][0]+[tr[tm][1]]
       raw[k,sid]=z;tally.update(runs=1,steps=len(tr))
      else:raise ValueError(name)
   assert not beg and not issue and all(tally[n]==cc[n] for n in ('reference','reference_steps','runs','steps'));used=set();ur=set()
   for k in 'UT':
    def inc(key,**v):M[k+'/'+key].update(v);local[k+'/'+key].update(v)
    facts=j(d/(k+'_inputs.json'));rows=j(d/(k+'_rows.json'));roots=facts['roots'];assert not (seen[k]&set(roots));seen[k].update(roots);assert [v['h'] for v in rows]==facts['receivers']
    for row in rows:
     h=row['h'];root=roots[h];b=facts['b'][h];g=facts['g'][h];allowed=facts['legal'][h];x=prep(public[k+'_x'][h],b,g,allowed);ref=refs[k,row['ref']];ur.add((k,row['ref']));assert tuple(ref[:2])==(h,root);arms={}
     for nm,v in row['arms'].items():
      sid=v['id'];used.add((k,sid));z=raw[k,sid];_,_,_,_,hh,rt,e,pack,end,tr,req,cards=z;dc=pack[3];assert pack[1:3]==[nm,nm] and (hh,rt)==(h,root) and allowed[e] and dc==v['late'];model=models[k]['ordinary' if nm=='ordinary' else 'live'];expect=b if nm=='native' else model.early(x,b,allowed,True);assert e==expect;term=None
      if nm not in ('first_only','native'):
       for t in range(5,len(tr)):
        o=tr[t][0]+[tr[t][1]];own=state(o,tr[t-1][2],tr[4][2],req[t-1],tr[4][0]);y=model.late(design(x,e,t,own,np.zeros(LIVE,'f'),0 if nm=='open' else 1));vals=y[:4]-y[4];old_idx=int(vals.argmax());nominal=tr[t][1];w=float(y[5])
        if nm=='identity':vals[nominal]=0.
        if nm=='skip' and old_idx==nominal:vals[:]=0.
        aa=int(vals.argmax());va=float(vals[aa]);rowc=cards[t-5];assert rowc[:4]==[t,o,req[t-1],tr[t-1][2]] and rowc[6]==aa and abs(rowc[7]-va)<1e-6 and abs(rowc[8]-w)<1e-6
        if va>max(0,w)+1e-8:term=[t,aa];break
       assert term==dc and len(cards)==((term[0]+1 if term else len(tr))-5)
      elif dc or cards:raise AssertionError(nm)
      if nm in ('identity','skip'):assert dc is None or dc[1]!=tr[dc[0]][1]
      arms[nm]=(e,dc,end,tr,req)
     assert len({arms[nm][0] for nm in ('first_only','open','live','skip','identity')})==1;ys={nm:u(ref[2],v[2],g)-u(ref[2],arms['native'][2],g) for nm,v in arms.items()};assert ys==row['gain'];ldc=arms['live'][1];lzero=bool(ldc and ldc[1]==arms['live'][3][ldc[0]][1])
     for nm,(e,dc,end,tr,req) in arms.items():
      dy=ys[nm];is_def=bool(dc and dc[1]==tr[dc[0]][1]);inc('arm/'+nm,n=1,net=dy,help=int(dy>0),harm=int(dy<0),commit=int(dc is not None),default_commit=int(is_def),default_before_end=int(is_def and dc[0]+1<len(tr)),actually_changed_request=int(dc is not None and not is_def),steps=len(tr))
     for a,bb in [('identity','live'),('skip','live'),('identity','skip'),('identity','first_only'),('identity','ordinary'),('live','open')]:
      va,vb=arms[a],arms[bb];dy=ys[a]-ys[bb];at=next((t for t,(x,y) in enumerate(zip(va[4],vb[4])) if x!=y),None);ex=next((t for t,(x,y) in enumerate(zip(va[3],vb[3])) if x[2]!=y[2]),None);assert ex is not None or (va[2]==vb[2] and dy==0)
      if a in ('identity','skip') and bb=='live' and not lzero:assert at is None and va==vb
      for st in ['all','original_noop' if lzero else 'original_other']:inc('paired/'+a+':'+bb+'/'+st,n=1,net=dy,help=int(dy>0),harm=int(dy<0),submitted_different=int(at is not None),executed_different=int(ex is not None),terminal_different=int(va[2]!=vb[2]))
      ky=k+'/'+a+':'+bb+('/help' if dy>0 else '/harm')
      if dy and ky not in E:E[ky]=dict(source=i,k=k,panel=pan,root=root,reference=ref[2],goal=g,early=va[0],original_commit=vb[1],original_nominal_here=(vb[3][vb[1][0]][1] if vb[1] else None),revised_commit=va[1],first_actual_difference=ex,ends=[va[2],vb[2]],net=dy)
   assert used==set(raw) and ur==set(refs)
  per[i]=dict(local)
 put(out/'all.json',dict(metrics=dict(M),by_source=per,examples=E,cost=cost));print(dict(cost))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);work(P/ap.parse_args().run)

