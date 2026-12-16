from exam421 import *
from read419 import opening,verify_trip,fresh
def audit(arg):
 i,out,wire=arg;M=oldactor(False);N=base_net();C=learned(False);R=loader(False);ww=weights(wire);ct=Counter();physical=Counter();cost=Counter();cr=[];starts=[]
 for w in range(1 if wire else 16):
  for k in 'UT':
   fo=out/'capture'/str(i)/f'window_{w}_{k}';rr,ms,z,gr,cs,n,ph,bi=opening(fo,i,k,w,wire,'blind',N,M);ct.update(n);physical.update(ph);cost.update(bi);assert z['funded']==gr;starts.extend(r['rt'] for r in z['rows'].values())
   start=next(ix for ix,a in ms if a[0]=='fund19');pb,pp=next((ix,a[1]) for ix,a in ms if a[0]=='book421');seal,dec=next((ix,a[1]) for ix,a in ms if a[0]=='seal421');end=next(ix for ix,a in ms if a[0]=='end421');marks={(a[1],a[2]):(ix,a[3],a[4]) for ix,a in ms if a[0]=='answer421'};assert start<pb<seal<end and z['proposals']==pp and dec==z['dec'];expected=book(M,C,R,ww,cs,gr,i,k,w);assert set(pp)==set(expected)==set(dec)=={u for u,r in z['rows'].items() if 'O421' in r or 'Y421' in r}
   for u,c in expected.items():
    saved=pp[u]
    for key in c:
     if key=='arms':assert c[key]==saved[key]
     else:np.testing.assert_allclose(c[key],saved[key],rtol=2e-6,atol=5e-9)
    a=z['rows'][u];cd=cs[u];wi=int(u.split(':')[0]);raw=rr[wi];ta=cd['tar'];obs=[];cc=[];lo=pb;assert len(a['O421'])==4 and len(a['Y421'])==32
    for t,z1 in enumerate(a['O421'],4):
     line,ob,actions=marks[u,t];assert lo<line<seal
     ds=verify_trip(raw,k,a,z1,cd['ps'],t,lo,line,'test421');assert set(ds)==set(ta);seen=[token(z1,j) for j in ta];assert seen==ob
     for arm,(q,tab) in c['arms'].items():
      v=tab[seen[q]];assert v==dec[u][t-4][arm]==actions[arm] and (v<0 or v==q or c['rights'][v]);assert all(j<0 or j==q or c['rights'][j] for j in tab)
     obs.append(seen);cc.append([ds[j] for j in ta]);lo=line
    y=np.array([fresh(raw,k,a,z1,cd['ps'],t,seal,'held421') for t,z1 in enumerate(a['Y421'],24)])
    assert max(raw[k,sid][1] for ids in a['Y421'] for sid in ids[2].values())<end
    cr.append(dict(i=i,k=k,w=w,u=u,id=a['rt'],tar=ta,first=c['first'],firstobs=c['firstobs'],inc=c['inc'],card=c,obs=obs,steps=cc,actions=dec[u],Yhalf=[y[:16].sum(0).tolist(),y[16:].sum(0).tolist()]))
   ct.update(test_wholes=8*len(pp),held_wholes=64*len(pp))
 training=P/('wire_practice' if wire else 'practice1');trainids=set()
 for s in read(training/'audit.json')['workers']:trainids.update(map(int,np.load(training/f"data_{s['i']}.npz")['id']))
 assert not trainids.intersection(starts)
 f=out/'stored'/f'{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=3) as g:g.write(encode_json(cr))
 return dict(i=i,counts=ct,physical=physical,common_cost=cost,nrows=len(cr),sha=sha(f),test_range=[min(starts),max(starts)])
if __name__=='__main__':
 o=P/sys.argv[1];e=read(o/'exit.json');s=read(o/'start.json');assert e['complete'] and all(sha(P/n)==v for n,v in s['versions'].items());fit=P/('wire_fit' if s['wire'] else 'fit1');assert s['fit']==sha(fit/'exit.json');(o/'stored').mkdir()
 with ProcessPoolExecutor(len(s['ids'])) as ex:rs=list(ex.map(audit,[(i,o,s['wire']) for i in s['ids']]))
 for a,b in zip(rs,e['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(o/'audit.json',dict(complete=True,workers=rs));print([(a['i'],a['nrows']) for a in rs])
