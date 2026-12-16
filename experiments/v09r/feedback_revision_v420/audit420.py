from read420 import opening,verify_trip,fresh
from exam420 import *
from actor420 import choose,conjugate
def worker(arg):
 i,out,wire=arg;N=base_net();M=oldactor(False);ch=learned(False);V=loader(wire);ct=Counter();phys=Counter();cost=Counter();result=[];local=P20/('wire_practice' if wire else 'practice1');used=set(np.load(local/f'data_{i}.npz')['id'].tolist());used.update(np.load(V19/'practice1'/f'data_{i}.npz')['id'].tolist())
 for w in range(1 if wire else 20):
  for k in 'UT':
   fo=out/'capture'/str(i)/f'window_{w}_{k}';R,ms,dd,gr,cs,n,ph,st=opening(fo,i,k,w,wire,'blind',N,M);ct.update(n);phys.update(ph);cost.update(st);rows=dd['rows'];assert gr==dd['funded'] and not used.intersection(r['rt'] for r in rows.values())
   fi=next(ix for ix,a in ms if a[0]=='fund19');pi,pp=next((ix,a[1]) for ix,a in ms if a[0]=='predict20');si,lk=next((ix,a[1]) for ix,a in ms if a[0]=='seal20');end=next(ix for ix,a in ms if a[0]=='end20');marks={(a[1],a[2]):(ix,a[3:]) for ix,a in ms if a[0]=='answer20'}
   assert fi<pi<si<end and pp==dd['predictions'] and lk==dd['locks'] and set(pp)==set(gr['0']+gr['1'])==set(lk)=={u for u,r in rows.items() if 'paid20' in r or 'held20' in r} and len(marks)==4*len(pp)
   for u,card in pp.items():
    r=rows[u];c=cs[u];p=issue20(M,ch,V,c);assert p.keys()==card.keys()
    for s in ('routes','oldstop','newstop','old_null','ask','first','firstobs','nomination_relative','inc','allowed'):assert p[s]==card[s]
    for s in ('old_p','new_p','old_c','new_c','emp_pre','emp_values'):np.testing.assert_allclose(p[s],card[s],atol=2e-8,rtol=3e-6)
    j=card['ask'];a=c['tar'][j];wp=R[int(u.split(':')[0])];last=pi;obs=[];bills=[];trace=[];assert len(r['paid20'])==4 and len(r['held20'])==32
    for t,z in enumerate(r['paid20'],4):
     ix,(given,yy,dec)=marks[u,t];paid=verify_trip(wp,k,r,z,c['ps'],t,last,ix,'exam20');o=token(z,a);assert ix<si and j==given and yy==o and set(paid)=={a};last=ix;ds={n:rt[o] for n,rt in p['routes'].items()};assert lk[u][t-4]==dec==ds
     actual_old=M.view(c['bu'],c['inc'],[(c['s'],c['o']),(j,o)]);assert int(actual_old['old'][0])==ds['old'];np.testing.assert_allclose(np.array(card['old_c'])[o]@VAL,actual_old['v'][0],atol=3e-7,rtol=2e-6);assert all(x==-1 or p['allowed'][x] for x in ds.values());obs.append(o);bills.append(paid[a]);trace.append(ds)
    Y=np.array([fresh(wp,k,r,ids,c['ps'],t,si,'held20') for t,ids in enumerate(r['held20'],24)]);assert max(wp[k,sid][1] for ids in r['held20'] for sid in ids[2].values())<end
    counts=[(Y[a:a+16,:,None]==VAL).sum(0).tolist() for a in (0,16)];result.append(dict(i=i,k=k,w=w,u=u,root=r['rt'],tar=c['tar'],card=card,obs=obs,cost=bills,actions=trace,Yhalf=counts))
   ct.update(paid_wholes=4*len(pp),held_wholes=64*len(pp))
 file=out/'stored'/f'{i}.json.gz'
 with gzip.open(file,'xt',encoding='utf8') as f:f.write(encode_json(result))
 return dict(i=i,counts=ct,physical=phys,common_cost=cost,sha=sha(file),studied=len(result))
if __name__=='__main__':
 out=P20/sys.argv[1];s=read(out/'start.json');e=read(out/'exit.json');fit=P20/('wire_fit' if s['wire'] else 'fit1')
 assert e['complete'] and s['v419']==sha(V19/'fit1'/'exit.json') and s['fit']==sha(fit/'exit.json') and all(sha(P20/n)==v for n,v in s['versions'].items());(out/'stored').mkdir()
 with ProcessPoolExecutor(len(s['ids'])) as ex:r=list(ex.map(worker,[(i,out,s['wire']) for i in s['ids']]))
 for a,b in zip(r,e['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(out/'audit.json',dict(complete=True,workers=r));print([(v['i'],v['studied']) for v in r])

