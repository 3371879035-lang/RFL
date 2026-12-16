from pathlib import Path
from collections import Counter
import sys,pickle,json,gzip,numpy as np
from program402 import Belief
from hypothesis402 import hypotheses
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def run():
 root=P/sys.argv[1];o=P/sys.argv[2];o.mkdir();C=j(root/'start.json')['cfg'];acc={};N=Counter();source={};timeinfo={};tags=[n for n in ('initial','min10','min20','last') if (root/str(C['sources'][0])/(n+'.pkl')).exists()];assert tags[-1]=='last'
 with gzip.open(o/'matched.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for i in C['sources']:
   hs=root/str(i);snap={}
   for n in tags:
    with (hs/(n+'.pkl')).open('rb') as g:snap[n]=pickle.load(g)
   timeinfo[str(i)]={n:{k:[snap[n][k]['steps'],snap[n][k]['newest']] for k in 'UT'} for n in tags};rows={}
   for dd in sorted(hs.glob('*_blind')):
    for k in 'UT':
     for r in j(dd/(k+'_record.json'))['failures']:
      x=np.array(r['x'],'f');c=np.array(r['alias']);Y=np.array(r['table']);future=Y[2:].mean(0);H,ok=hypotheses(c);Ht=H@future;err=lambda theta:float(np.mean((theta[ok]-Ht[ok])**2));Bs={};qs={}
      for n in tags:
       ss=snap[n][k];B=Bs[n]=Belief(x,c,ss['moment'],ss['freq']);qs[n]=int(np.argmax(ss['ask'].predict(B)))
      assert qs['last']==r['qs']['learned'];N[i,k]+=1;out={}
      for recv,B in Bs.items():
       base=int(B.ii[np.argmax(B.m[B.ii])]);only,_=B.second(base,B.m,B.C,Y[1,base]-Y[1,0]);baseline=err(H@B.m);keep,nom=B.all(Y[0],Y[1]);gains=future[keep]-future[0];un=gains.mean();maskloss=[]
       for q in range(len(B.pairs)):
        a,b=B.pairs[q];pp,mm,cc=B.first(q,Y[0,a]-Y[0,b]);maskloss.append(err(H@mm))
       for ask in tags+['uniform','confirm_only']:
        q=qs.get(ask);u=un if ask=='uniform' else future[only]-future[0] if ask=='confirm_only' else gains[q];l=np.mean(maskloss) if ask=='uniform' else baseline if ask=='confirm_only' else maskloss[q];changed=np.mean(keep!=only) if ask=='uniform' else 0 if ask=='confirm_only' else int(keep[q]!=only)
        v=[float(u),float(u-un),float(u-(future[only]-future[0])),float(l),float(l-baseline),float(changed)];key=f'{ask}/{recv}';acc.setdefault(key,np.zeros(len(v)))[:]+=v;rows.setdefault(key,np.zeros(len(v)))[:]+=v;out[key]=v
       if recv=='last':assert keep[qs['last']]==r['kept']['learned'] and only==r['kept']['confirm_only']
      f.write(json.dumps(dict(source=i,k=k,root=r['root'],questions=qs,value=out),separators=(',',':'))+'\n')
   counts=sum(N[i,k] for k in 'UT');source[str(i)]={k:(v/counts).tolist() for k,v in rows.items()}
 n=sum(N.values());names=['held_utility_gain','advantage_over_uniform_same_reader','advantage_over_confirm_only_same_reader','first_effect_raw_mse','mse_change_vs_own_prior','keeper_differs_from_no_first'];d=dict(tags=tags,keys=names,failed_roots=n,source=source,overall={k:(v/n).tolist() for k,v in acc.items()},dose=timeinfo);(o/'dose.json').write_text(json.dumps(d,separators=(',',':')),encoding='utf8');print(n,'held failed roots;',[(t,d['overall'][f'{t}/{t}'][:3]) for t in tags])
if __name__=='__main__':run()

