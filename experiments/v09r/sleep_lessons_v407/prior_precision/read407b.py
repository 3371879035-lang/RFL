from pathlib import Path
import sys
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P.parent))
from audit407 import j,sha,reconstruct,uc,nsteps,loss,equal,metrics,Counter,defaultdict,gzip,json,np,write
from collections import Counter
def main():
 run=P/sys.argv[1];a=j(run/'exit.json');assert a['complete'];counts=defaultdict(Counter);A=[];sc=[];mxe=0;ns=Counter()
 for w in a['workers']:
  i=w['i'];by=defaultdict(Counter);ct=Counter();seen=set();counter=Counter()
  for d in sorted((run/'capture'/str(i)).glob('*_blind')):
   courses=j(d/'issued_courses.json');raw={};locks={}
   with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
    for ix,line in enumerate(f):
     v=json.loads(line);k,stage,tag=v[:3]
     if tag in ('episode','ref','edit'):
      raw[k,v[3]]=v,ix;ct['episodes']+=1;ct['steps']+=nsteps(v);ct['refs']+=tag=='ref';ct['conditional_edits']+=tag=='edit'
     if tag in ('issue_B','issue_diagnostic','issue_whole','lock'):locks[k,v[3],tag]=v,ix
   for k in 'UT':
    L=courses[k];sc.append(L['scalar_scale']);mxe=max(mxe,L['pooled_error']);assert len(set(L['roots']))==16 and L['chosen']==int(np.argmax(L['scores']))
    for r in j(d/(k+'_cases.json')):
     h,g=r['h'],r['g'];assert (k,r['root']) not in seen;seen.add((k,r['root']))
     rt=r['root'];start=67140700000 if run.name.startswith('wire') else 64740700000;assert start<=rt<start+6500000
     b,o=raw[k,r['first'][0]];assert b[4:6]==[h,-1] and r['failed']==(not bool(b[8]&g)) and locks[k,h,'issue_B'][1]<o
     counter['ordinary']+=1;counter['failed']+=r['failed']
     if 'students' not in r:assert (k,h,'issue_diagnostic') not in locks;continue
     counter['eligible']+=1;opts=r['opts'];assert len(set(map(tuple,opts)))==5 and all(b[10][x[0]]==x[1] for x in opts)
     iq,ix=locks[k,h,'issue_diagnostic'];nom,nt=locks[k,h,'issue_whole'];keep,lt=locks[k,h,'lock'];assert o<ix<nt<lt and iq[4]==opts
     def trip(ids,t,limit):
      b,x=raw[k,ids[0]];f,y=raw[k,ids[1]];assert b[4:6]==f[4:6]==[h,t];oo=[x,y];yy={};ss={}
      for q,eid in ids[2].items():
       e,z=raw[k,eid];yy[q]=reconstruct(b,f,e,opts[int(q)],g);oo.append(z);ss[q]=nsteps(b)+nsteps(f)+nsteps(e)
      assert all(limit[0]<n<limit[1] for n in oo)
      return yy,ss,[int(bool(b[8]&g)),uc(b[8],f[6][7],g)]
     obs,st,_=trip(r['probe'],0,(ix,nt));co,st2,_=trip(r['confirm'],1,(nt,lt));assert obs==r['observed'] and co==r['confirmed'];truth=[]
     for n,f in enumerate(r['future']):
      future,_,base=trip(f['ids'],n+2,(lt,10**12));assert future==f['y'] and set(future)==set('01234') and f['base']==base;truth.append(future['4'][0])
     for role,s in r['students'].items():
      assert s['q']==iq[5][role] and s['nom']==nom[4][role][0] and s['q'] in range(4) and s['nom'] in range(4);equal(s['pre'],iq[6][role]);equal(s['post'],nom[4][role][1]);equal(loss(s['pre'],truth),s['before_loss']);equal(loss(s['post'],truth),s['loss'])
      assert s['keep']==(co[str(s['nom'])][1]>0)==keep[4][role];s['online_steps']=st[str(s['q'])]+st2[str(s['nom'])]
      m=metrics(r,role);ds=by[role];ds['n']+=1
      for kx,val in m.items():ds[kx]+=val
  assert ct==Counter(w['native']) and counter==Counter(w['counts']);ns.update(counter)
  for name,v in by.items():counts[name].update(v)
  A.append(dict(source=i,eligible=counter['eligible'],mean={k:{'B':c['post']/c['n'],'return':c['gain']/c['n']} for k,c in by.items()}))
 res=dict(counts=ns,role_means={k:{name:v/c['n'] for name,v in c.items() if name!='n'} for k,c in counts.items()},role_sums=counts,source=A,max_pooled_abs_error=mxe,linear_scale_range=[min(sc),max(sc)],mean_scale=float(np.mean(sc)),native={k:sum(x['native'][k] for x in a['workers']) for k in a['workers'][0]['native']},wall=a['wall'])
 write(run/'audited.json',res);print(json.dumps({k:(v['post'],v['gain']) for k,v in res['role_means'].items()}))
if __name__=='__main__':main()

