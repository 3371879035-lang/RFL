"""Export NumPy-only inference and replay both ordinary actions and failure decisions from unseen episodes."""
from pathlib import Path
from collections import Counter,defaultdict
import sys,json,shutil,pickle,zipfile,gzip,hashlib,numpy as np
P=Path(__file__).resolve().parent;A=P.parent/'practice_to_revise_v401'
def j(p):return json.loads(p.read_bytes())
def util(r,b,g):return -1 if r&~b else int(bool((b&~r)&g))
def replay(stream,raw,ct):
 tr,su=raw[9:11];di=[t[2] for t in tr];assert stream.early==su[4];ct['early']+=1
 for t in range(5,len(tr)):assert stream.next(t,tr[t][0]+[tr[t][1]],su[:t],di[:t],tr[4][0])==su[t];ct['streamed_steps']+=1
def main():
 main=P/sys.argv[1];sup=P/sys.argv[2];o=P/sys.argv[3];o.mkdir()
 for n in ('program402.py','hypothesis402.py','actor402.py'):shutil.copyfile(P/n,o/n)
 for n in ('policy400.py','policy401.py'):shutil.copyfile(A/'portable'/n,o/n)
 sys.path.insert(0,str(o));from actor402 import Agent
 cfg=j(main/'start.json')['cfg'];tot=Counter()
 for i in cfg['sources']:
  with (main/str(i)/'last.pkl').open('rb') as f:snap=pickle.load(f)
  for k in 'UT':
   d=o/str(i)/k;d.mkdir(parents=True);shutil.copyfile(A/'portable'/str(i)/k/'early.npz',d/'early.npz')
   with (A/'run1'/str(i)/(k+'_last.pkl')).open('rb') as f:late=pickle.load(f)['inc']
   with (d/'actor.pkl').open('xb') as f:pickle.dump((late,snap[k],np.load(P/'tuition1'/f'{i}{k}.npy')),f,protocol=5)
   ag=Agent.load(d)
   for root,xtra in ((main,False),(sup,True)):
    for fold in sorted((root/str(i)).glob('*_blind')):
     zz=np.load(fold/'public_before.npz');features=zz[k+'_x'];zz.close();ctxt={};raw={};ref={}
     with gzip.open(fold/('paths.jsonl.gz' if xtra else 'native.jsonl.gz'),'rt',encoding='utf8') as f:
      for line in f:
       v=json.loads(line);op=v[2]
       if v[0]!=k:continue
       if op=='episode':raw[v[3]]=v
       elif op=='ref':ref[v[3]]=v
       elif op=='context':ctxt[v[3]]=v
     if xtra:normal=j(fold/(k+'_trials.json'));routes={s['h']:s for s in normal if 'qs' in s}
     else:
      dat=j(fold/(k+'_record.json'));normal=dat['normal'];routes={s['h']:s for s in dat['failures']}
     for ordinary in normal:
      h=ordinary['h'];ctx=ctxt[h];rt,g,b,e,legal=ctx[4:9];z0=raw[ordinary['normal' if xtra else 'sid']];ep=ag.begin(features[h],b,g,legal);replay(ep.enact(),z0,tot);inquiry=ep.after(dict(bit=z0[8],tr=z0[9],sub=z0[10]));assert (inquiry is not None)==(h in routes);tot['normal']+=1
      if inquiry is None:tot['successful_no_diagnosis']+=1;continue
      r=routes[h];receipts=r['receipts'];cases={'practical':'practical','explanation':'explanation','covariance':'covariance','confirm_only':'confirm_only'} if xtra else {'learned':'practical','confirm_only':'confirm_only'}
      rc=lambda t,slot:util(ref[receipts[t][0]][6][7],raw[receipts[t][slot+1]][8],g)
      for n,method in cases.items():
       p=inquiry.select(method);assert p.q==r['qs'][n];a,b=p.pair;s=p.nominate(rc(0,a)-rc(0,b));keep=p.keep(rc(1,s)-rc(1,0));assert s==r['nom'][n] and keep==r['kept'][n];tot['paired_investigations_replayed']+=1;replay(ep.enact(keep),raw[receipts[2][keep+1]],tot)
 (o/'README.md').write_text('V402 NumPy inference. Import Agent from actor402. Load ONLY these trusted locally generated checkpoints. Agent.load(source_track_path).begin(public_features,ordinary_request,goal,legal) supplies .enact(slot).early and .next(clock,public_frame,submitted,delivered,initial_frame); episode.after(actual_trace_with_sub_tr_bit) returns None on success. On failure inquiry.select("practical" or "explanation") returns .pair; run both referenced whole programs with a matched new disturbance, feed observed utility difference to .nominate(). On another independent disturbance actually run the nominee and the original whole program and give the difference to .keep(). Only then enact the final retained slot. Utility uses two actually obtained outcomes and the public goal, not future truth. This interface is for the tested simulator observation/action schema, not a general-purpose model.\\n',encoding='utf8')
 (o/'replay.json').write_text(json.dumps(tot),encoding='utf8');zipname=P/(o.name+'.zip')
 with zipfile.ZipFile(zipname,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as f:
  for path in sorted(z for z in o.rglob('*') if z.is_file() and '__pycache__' not in z.parts):f.write(path,path.relative_to(o))
 with zipfile.ZipFile(zipname) as f:assert f.testzip() is None
 print(str(zipname),zipname.stat().st_size,'bytes;',dict(tot))
if __name__=='__main__':main()

