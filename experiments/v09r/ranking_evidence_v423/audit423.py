from exam423 import *
from read419 import opening,verify_trip,fresh
def job(args):
 i,o,wire=args;N=base_net();M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);B,Y,models,ow=equip(wire);ct=Counter();ph=Counter();cost=Counter();rr=[];rootids=set()
 for w in range(1 if wire else 32):
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';raw,ms,d,gr,cs,co,phys,bill=opening(fo,i,k,w,wire,'blind',N,M);ct.update(co);ph.update(phys);cost.update(bill);rootids.update(r['rt'] for r in d['rows'].values());pp=public_batch(cs,gr,M,C,R,ws,B);coin=lottery(pp,gr,i,k,w);get=lambda a:next((ix,v) for ix,v in ms if v[0]==a);fi,_=get('fund19');ti,tt=get('tickets423');pl,cc=get('predict423');sl,aa=get('seal423');end,zz=get('end423');assert fi<ti<pl<sl<end and zz[1]==len(pp) and gr==d['funded'] and tt[1]=={u:p['J'] for u,p in pp.items()} and cc[1]==d['cards'] and aa[1]==d['actions'] and set(pp)==set(cc[1])=={u for u,v in d['rows'].items() if 'incident423' in v or 'verify423' in v or 'future423' in v}
   zz={v[1]:(ix,*v[2:]) for ix,v in ms if v[0]=='incident423'};vs={(v[1],v[2]):(ix,*v[3:]) for ix,v in ms if v[0]=='test423'}
   for u,p in pp.items():
    c=cs[u];r=d['rows'][u];R0=raw[int(u.split(':')[0])];tr=c['tar'][p['J']];il,j,tok=zz[u];T=r['incident423'];ccost=verify_trip(R0,k,r,T,c['ps'],4,ti,il,'incident423');assert il<pl and set(ccost)=={tr} and j==p['J'] and tok==token(T,tr);ca=card(B,Y,p,tok,process(T,tr),c['inc'],models,ow,coin[u]);sv=d['cards'][u]
    for key,val in ca.items():
     if key in ('rule','oldrule','arms'):assert val==sv[key]
     else:np.testing.assert_allclose(val,sv[key],rtol=2e-6,atol=6e-8)
    assert ca['base']==int(p['a'][tok]) and len(r['verify423'])==4 and len(r['future423'])==32
    mass=np.asarray(sv['mass']);post=np.asarray(sv['posterior']);prior=np.asarray(sv['pi']);np.testing.assert_allclose((post*mass[...,None]).sum((1,2)),np.stack([prior]*2),atol=1e-6)
    paid=[];yy=[];bits=[];low=pl;s=ca['first'];ta=c['tar'];ar=d['actions'][u]
    for t,z in enumerate(r['verify423'],5):
     line,v0,b0,ac0=vs[u,t];ppaid=verify_trip(R0,k,r,z,c['ps'],t,low,line,'verify423');assert set(ppaid)==set(ta) and line<sl;vv,bb,ac=verify(B,ca,ta,z);assert vv==v0 and bb==b0 and ac==ac0==ar[t-5]
     for name,(q,route,kind) in ca['arms'].items():
      b=bb[0 if kind=='r' else 1][q] if kind!='n' else 0;assert ac[name]==route[b][vv[q]] and ac[name] in {-1,ca['base'],q}
     yy.append(vv);bits.append(bb);paid.append([ppaid[ta[s]],ppaid[ta[1-s]]]);low=line
    YF=np.asarray([fresh(R0,k,r,ids,c['ps'],t,sl,'held423') for t,ids in enumerate(r['future423'],24)])[:,[s,1-s]];assert max(R0[k,a][1] for ids in r['future423'] for a in ids[2].values())<end
    rr.append(dict(i=i,w=w,k=k,u=u,id=r['rt'],card=sv,Yhalf=[YF[:16].sum(0).tolist(),YF[16:].sum(0).tolist()],obs=yy,bits=bits,cost=paid,cost4=ccost[tr],actions=ar))
   ct.update(incident_wholes=len(pp),validation_wholes=8*len(pp),future_wholes=64*len(pp))
 for src in [V21/'practice1',P22/'practice1',P23/'practice1']:
  for f in src.glob('data_*.npz'):
   with np.load(f) as z: assert not rootids.intersection(map(int,z['id']))
 f=o/'stored'/f'{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=2) as g:g.write(encode_json(rr))
 return dict(i=i,physical=ph,counts=ct,common_cost=cost,n=len(rr),sha=sha(f),range=[min(rootids),max(rootids)])
if __name__=='__main__':
 o=P23/sys.argv[1];e=read(o/'exit.json');s=read(o/'start.json');fit=P23/('wire_fit' if s['wire'] else 'fit1');assert e['complete'] and s['fit']==sha(fit/'exit.json') and s['old']==sha(P22/'fit1'/'exit.json') and s['bank']==sha(P23/'bank'/'halves.npz') and s['archive']==sha(P22/'bank'/'memory.npz') and all(sha(P23/n)==a for n,a in s['versions'].items());(o/'stored').mkdir()
 with ProcessPoolExecutor(len(s['ids'])) as ex:rr=list(ex.map(job,[(i,o,s['wire']) for i in s['ids']]))
 for r,z in zip(rr,e['workers']):assert r['physical']==z['physical'] and r['counts']==z['counts']
 dump(o/'audit.json',dict(complete=True,workers=rr));print([(r['i'],r['n']) for r in rr])
