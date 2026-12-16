"""Standalone distillation-free packaging: use the exact trained heads and check saved native observations; no new case training."""
import shutil,sys,json,gzip,numpy as np,zipfile,hashlib
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def main():
 prior=P/sys.argv[1];run=P/sys.argv[2];out=P/sys.argv[3];shutil.copytree(prior,out);cfg=j(run/'start.json')['cfg'];wire=cfg['sources']==[3];src=P/('receipt_tuition_wire2' if wire else 'receipt_tuition1')
 for n in ('receipt402_r2.py','receipt_actor402_r2.py'):shutil.copyfile(P/n,out/n)
 sys.path.insert(0,str(out));from actor402 import Agent
 from receipt_actor402_r2 import ReceiptTrial,MODES
 result=Counter()
 for i in cfg['sources']:
  for k in 'UT':
   ck=out/str(i)/k;shutil.copyfile(src/f'{i}{k}.npz',ck/'receipt.npz');agent=Agent.load(ck)
   with np.load(ck/'receipt.npz') as m:weights=[m[f'w{jj}'] for jj in range(3)]
   for d in sorted((run/str(i)).glob('*_blind')):
    raw={};ref={};context={}
    with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as g:
     for row in map(json.loads,g):
      if row[0]!=k:continue
      if row[2]=='episode':raw[row[3]]=dict(tr=row[9],sub=row[10],bit=row[8])
      elif row[2]=='ref':ref[row[3]]=row[6][7]
      elif row[2]=='context':context[row[3]]=row
    zz=np.load(d/'public_before.npz');pub=zz[k+'_x'];zz.close()
    for r in j(d/(k+'_records.json')):
     h=r['h'];rt,g,b,e,legal=context[h][4:9];ep=agent.begin(pub[h],b,g,legal);q=ep.after(raw[r['original']]);result['ordinary']+=1
     if q is None:assert 'pair' not in r;result['success_no_diagnostic']+=1;continue
     tr=ReceiptTrial(q,weights);assert tr.pair.tolist()==r['pair'];rs,l,ri=r['first'];ut=lambda s,y:-1 if ref[s]&~raw[y]['bit'] else int(bool(g&raw[y]['bit']&~ref[s]));nom=tr.read(ut(rs,l)-ut(rs,ri),raw[l],raw[ri]);assert nom==r['nom'];result['paired_factual_read']+=1
     for name,p in nom.items():
      rs,l,ri=r['rs'][name];s=tr.keep(name,ut(rs,l)-ut(rs,ri));assert s==r['kept'][name];ev=raw[r['ids'][0][s+1]];o=ep.enact(s);ss=ev['sub'];path=ev['tr'];did=[a[2] for a in path];assert ss[4]==o.early
      for t in range(5,len(ss)):assert o.next(t,path[t][0]+[path[t][1]],ss[:t],did[:t],path[4][0])==ss[t];result['post_confirmation_steps']+=1
      result['whole_keeps_replayed']+=1
 text=out/'README.md'
 with text.open('a',encoding='utf8') as f:f.write('\nFactual receipt extension (no simulator or torch). Use a trusted local source/track directory with Agent.load(). After a failed episode: from receipt_actor402_r2 import ReceiptTrial; load np.load(checkpoint/"receipt.npz") weights w0,w1,w2; trial=ReceiptTrial(inquiry,weights). Run both whole programs in trial.pair under matched shocks, supply trial.read(actual_utility_difference,left_public_trajectory,right_public_trajectory). Select a fixed reader name (e.g. real_facts); test its entire nominated program vs its original on a fresh matched disturbance, call trial.keep(method,actual_difference), then execute ep.enact(kept_slot). All four methods are exposed for reproducibility, not a recommendation to pick one by blind scores. Personal observations contain tr, sub, bit.\\n')
 (out/'factual_replay.json').write_text(json.dumps(result),encoding='utf8');zipname=P/(out.name+'.zip')
 with zipfile.ZipFile(zipname,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
  for path in sorted(out.rglob('*')):
   if path.is_file() and '__pycache__' not in path.parts:z.write(path,path.relative_to(out))
 with zipfile.ZipFile(zipname) as z:assert z.testzip() is None
 print('zip',zipname.stat().st_size,'sha256',hashlib.sha256(zipname.read_bytes()).hexdigest(),'verified',dict(result))
if __name__=='__main__':main()

