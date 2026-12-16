from exam422 import *
from read419 import opening,verify_trip,fresh
def check(arg):
 i,o,wire=arg;M=oldactor(False);N=base_net();C=learned(False);R=loader(False);ww=weights421(False);B=Bank(P22/'bank'/'memory.npz');model=fitted(wire);ct=Counter();ph=Counter();cost=Counter();recs=[];starts=[];diffs=[]
 for w in range(1 if wire else 24):
  for k in 'UT':
   folder=o/'capture'/str(i)/f'window_{w}_{k}';raw,ms,z,gr,cs,n,p,bill=opening(folder,i,k,w,wire,'blind',N,M);ct.update(n);ph.update(p);cost.update(bill);rows=z['rows'];starts.extend(r['rt'] for r in rows.values());pp=public_batch(cs,gr,M,C,R,ww,B);coin=lottery(pp,gr,i,k,w);assert gr==z['funded'];trline,tickets=next((ix,a[1]) for ix,a in ms if a[0]=='ticket422');hl,cards=next((ix,a[1]) for ix,a in ms if a[0]=='hyp422');sl,ac=next((ix,a[1]) for ix,a in ms if a[0]=='seal422');fline=next(ix for ix,a in ms if a[0]=='fund19');end=next(ix for ix,a in ms if a[0]=='end422');assert fline<trline<hl<sl<end and z['tickets']==tickets and z['cards']==cards and z['actions']==ac and set(cards)==set(pp)==set(ac)=={u for u,r in rows.items() if 'incident422' in r or 'verify422' in r or 'future422' in r}
   incidents={a[1]:(ix,a[2],a[3]) for ix,a in ms if a[0]=='incident422'};trials={(a[1],a[2]):(ix,a[3],a[4],a[5]) for ix,a in ms if a[0]=='test422'}
   for u,p0 in pp.items():
    c=cs[u];r=rows[u];ta=c['tar'];RR=raw[int(u.split(':')[0])];s=c['s'];tr=ta[p0['J']];il,j0,ot=incidents[u];T=r['incident422'];ds=verify_trip(RR,k,r,T,c['ps'],4,trline,il,'incident422');assert il<hl and set(ds)=={tr} and j0==p0['J'] and ot==token(T,tr) and tickets[u][:1]==[j0];np.testing.assert_allclose(tickets[u][1:3],[p0['h'],p0['l']],rtol=1e-6);assert tickets[u][3]==p0['own'];card=issue(B,p0,ot,process(T,tr),model,coin[u]);saved=cards[u]
    for name in card:
     if name in ('arms','mine','placebo'):assert saved[name]==card[name]
     else:np.testing.assert_allclose(saved[name],card[name],atol=6e-8,rtol=3e-6)
    assert card['base']==int(p0['a'][ot]) and len(r['verify422'])==4 and len(r['future422'])==32;lo=hl;paid=[];yobs=[];flags=[]
    for t,tour in enumerate(r['verify422'],5):
     line,yo,bo,acts=trials[u,t];cc=verify_trip(RR,k,r,tour,c['ps'],t,lo,line,'verify422');assert set(cc)==set(ta) and line<sl;yy,bb,aa=pay(tour,c,card,B);assert aa==acts==ac[u][t-5] and bb==bo and yy==yo
     for name,(q,rt,meth) in card['arms'].items():
      bit=bb[meth][q] if meth!='none' else 0;assert aa[name]==rt[bit][yy[q]] and aa[name] in {-1,card['base'],q}
     paid.append([cc[ta[s]],cc[ta[1-s]]]);yobs.append(yy);flags.append(bb);lo=line
    yy=np.asarray([fresh(RR,k,r,sids,c['ps'],t,sl,'held422') for t,sids in enumerate(r['future422'],24)])[:,[s,1-s]];assert max(RR[k,a][1] for zf in r['future422'] for a in zf[2].values())<end
    recs.append(dict(i=i,k=k,w=w,u=u,id=r['rt'],inc=c['inc'],base=card['base'],tar=[ta[s],ta[1-s]],card=card,obs=yobs,bits=flags,cost=paid,common4_cost=ds[tr],actions=ac[u],Yhalf=[yy[:16].sum(0).tolist(),yy[16:].sum(0).tolist()]))
   ct.update(incident_wholes=len(pp),validation_wholes=len(pp)*8,future_wholes=len(pp)*64)
 tids=set()
 for a in (V21/'practice1',P22/('wire_practice' if wire else 'practice1')):
  for f in a.glob('data_*.npz'):
   with np.load(f) as z:tids.update(map(int,z['id']))
 assert not set(starts).intersection(tids);f=o/'stored'/f'{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=2) as d:d.write(encode_json(recs))
 return dict(i=i,counts=ct,physical=ph,common_cost=cost,n=len(recs),sha=sha(f),range=[min(starts),max(starts)])
if __name__=='__main__':
 o=P22/sys.argv[1];s=read(o/'start.json');e=read(o/'exit.json');fit=P22/('wire_fit' if s['wire'] else 'fit1');assert e['complete'] and sha(fit/'exit.json')==s['fit'] and sha(P22/'bank'/'memory.npz')==s['memory'] and all(sha(P22/k)==v for k,v in s['versions'].items());(o/'stored').mkdir()
 with ProcessPoolExecutor(len(s['ids'])) as ex:rr=list(ex.map(check,[(i,o,s['wire']) for i in s['ids']]))
 for a,b in zip(rr,e['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(o/'audit.json',dict(complete=True,workers=rr));print([(v['i'],v['n']) for v in rr])
