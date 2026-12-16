from pathlib import Path
import sys,pickle,json,numpy as np
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent/'inquiry_value_v402'));sys.path.insert(0,str(P));from component403 import joint,readout,weights,Skill
def read(p):return json.loads(p.read_bytes())
def build(items,ridge):
 xs=[];xf=[];rs=[];rf=[];tg=[];ut=[];w=[]
 for i,rt in items:
  rows=rt['alts'];sg=rt['sg']
  for z in rows:
   assert len(z['tests'])==4;f0=np.array(z['xs']);f1=np.array(z['xf']);xs.append(np.r_[1.,f0]);xf.append(np.r_[1.,f1]);test=z['tests'][0];rs.append(np.r_[1.,readout(f0,test,sg,False)]);rf.append(np.r_[1.,readout(f1,test,sg,True)]);tg.append(np.mean([joint(q['S'],sg) for q in z['tests'][2:]]));y=np.mean([q['Y'] for q in z['tests'][2:]],0);ut.append(y[1:]-y[0]);w.append(1./len(rows))
 return Skill((weights(xs,tg,w,ridge),weights(xf,tg,w,ridge)),weights(rf,ut,w,ridge),weights(rs,ut,w,ridge))
def main():
 p=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();assert read(p/'exit.json')['complete'];cfg=read(p/'start.json');S=cfg['cfg']['sources'];ridge=cfg['sp']['ridge'];data=[]
 for i in S:
  for d in sorted((p/str(i)).glob('*_practice')):
   for k in 'UT':
    for r in read(d/(k+'_records.json')):
     if 'alts' in r:data.append((i,r))
 summary={}
 for i in S:
  other=[v for v in data if v[0]!=i] if len(S)>1 else data;final=build(other,ridge);stats={k:np.array([2.,0.]) for k in ('scalar','rich')}
  for val in sorted(set(t for t,_ in other)):
   base=[z for z in other if z[0]!=val];inner=build(base,ridge) if base else final
   for _,r in (z for z in other if z[0]==val):
    rows=r['alts'];issue,_=inner.issue(rows,0)
    for n,typ in [('factual','rich'),('structural','scalar')]:
     rt=rows[issue[n]];p0,rough=inner.nominate(n,rt,r['sg']);y=rt['tests'][1]['Y'];d=y[p0]-y[0];truth=np.mean([v['Y'][p0]-v['Y'][0] for v in rt['tests'][2:]]);stats[typ]+=[(d-rough)**2,(d-rough)*(truth-rough)]
  final.alpha={k:float(z[1]/z[0]) for k,z in stats.items()}
  with (out/f'{i}.pkl').open('xb') as f:pickle.dump(final,f,protocol=5)
  summary[str(i)]=dict(actual_train_sources=sorted(set(t for t,_ in other)),roots=len(other),candidates=sum(len(r['alts']) for _,r in other),alpha=final.alpha)
 (out/'fit.json').write_text(json.dumps(summary),encoding='utf8');print(summary)
if __name__=='__main__':main()

