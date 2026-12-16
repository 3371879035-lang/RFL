from read419 import opening,fresh,verify_trip
from exam419 import *
def audit(arg):
 i,out,wire=arg;M=oldactor(False);N=base_net();ch=learned(wire);parent=TestValue(selected416(False));ct=Counter();phy=Counter();cost=Counter();rowsout=[];pr=P19/('wire_practice' if wire else 'practice1');trids=set(np.load(pr/f'data_{i}.npz')['id'].tolist())
 for w in range(1 if wire else 16):
  for k in 'UT':
   fo=out/'capture'/str(i)/f'window_{w}_{k}';rr,ms,dd,gr,cs,cc,ph,st=opening(fo,i,k,w,wire,'blind',N,M);ct.update(cc);phy.update(ph);cost.update(st);rows=dd['rows'];assert dd['funded']==gr and not trids.intersection(r['rt'] for r in rows.values())
   first={a[1]:ix for ix,a in ms if a[0]=='first19'};books={a[1]:(ix,a[3]) for ix,a in ms if a[0]=='book19'};rmark={(a[1],a[2]):(ix,a[3],a[4]) for ix,a in ms if a[0]=='read19'};fline=next(ix for ix,a in ms if a[0]=='fund19');pline,proposal=next((ix,a[1]) for ix,a in ms if a[0]=='propose19');seal,locks=next((ix,a[1]) for ix,a in ms if a[0]=='seal19');end=next(ix for ix,a in ms if a[0]=='end19');assert fline<pline<seal<end and proposal==dd['proposals'] and locks==dd['locks'] and books.keys()==cs.keys()
   for u,c in cs.items():
    s=c['s'];ctx,b=booking(M,ch,c['root'],c['px'],c['stats'],c['inc'],s);c['ctx']=ctx;c['book']=b;line,b0=books[u];wi=int(u.split(':')[0]);tc=rows[u]['common19'];verify_trip(rr[wi],k,rows[u],tc,c['ps'],3,line,fline,'common19');assert b0==rows[u]['book19'] and b0[0]==b[0] and first[u]<line;np.testing.assert_allclose([b0[1]]+b0[2],[b[1]]+b[2],rtol=2e-6,atol=3e-8)
   ex=proposals(M,ch,parent,cs,rows,gr,i,k,w);assert list(ex)==list(proposal) and set(ex)==set(locks) and set(ex)=={u for u,r in rows.items() if 'second19' in r or 'held19' in r}
   for u,pp in ex.items():
    stored=proposal[u];r=rows[u];c=cs[u];wi=int(u.split(':')[0]);R=rr[wi];s=c['s'];ta=c['tar'];ob=[];step=[];outacts=[];lo=pline
    for key in ('route','pre','stop','picks'):assert pp[key]==stored[key],(key,u)
    for key in ('gap','joint','moment'):np.testing.assert_allclose(pp[key],stored[key],rtol=2e-6,atol=3e-8)
    assert len(r['second19'])==4 and len(r['held19'])==32
    for t,z in enumerate(r['second19'],4):
     line,rawob,dec=rmark[u,t];ds=verify_trip(R,k,r,z,c['ps'],t,lo,line,'exam_pair19');assert set(ds)==set(ta) and line<seal;lo=line;os=[token(z,ta[s]),token(z,ta[1-s])];assert rawob==os;ar=[pp['route'][j][os[j]] for j in (0,1)];ll={n:ar[which] for n,which in pp['picks'].items()};assert dec==ll==locks[u][t-4];ob.append(os);step.append([ds[ta[s]],ds[ta[1-s]]]);outacts.append(ar)
     for j in (0,1):
      v=M.view(c['bu'],c['inc'],[(s,c['o']),(s if not j else 1-s,os[j])]);nat=int(v['old'][0]);assert ar[j]==(0 if nat<0 else 1+int(nat!=s))
    Y=np.array([fresh(R,k,r,ids,c['ps'],t,seal,'held19') for t,ids in enumerate(r['held19'],24)]);assert max(R[k,sid][1] for ids in r['held19'] for sid in ids[2].values())<end
    yc=np.stack([np.zeros(len(Y),int),Y[:,s],Y[:,1-s]],axis=1);rowsout.append(dict(i=i,k=k,w=w,u=u,root=r['rt'],inc=c['inc'],first=s,receipt=c['o'],tar=ta,stop=pp['stop'],picks=pp['picks'],pre=pp['pre'],gap=pp['gap'],joint=pp['joint'],moment=pp['moment'],book_by_receipt=c['book'][2],route=pp['route'],obs=ob,actions=outacts,step=step,Yhalf=[yc[:16].sum(0).tolist(),yc[16:].sum(0).tolist()]))
   ct.update(actual_pair_wholes=8*len(ex),held_wholes=64*len(ex))
 file=out/'stored'/f'{i}.json.gz'
 with gzip.open(file,'xt',encoding='utf8') as fp:fp.write(encode_json(rowsout))
 return dict(i=i,counts=ct,physical=phy,common_cost=cost,rows=len(rowsout),sha=sha(file))
if __name__=='__main__':
 out=P19/sys.argv[1];s=read(out/'start.json');ex=read(out/'exit.json');fit=P19/('wire_fit' if s['wire'] else 'fit1')
 assert ex['complete'] and sha(fit/'exit.json')==s['fit'] and all(sha(P19/n)==h for n,h in s['versions'].items());(out/'stored').mkdir()
 with ProcessPoolExecutor(len(s['ids'])) as p:rs=list(p.map(audit,[(i,out,s['wire']) for i in s['ids']]))
 for a,b in zip(rs,ex['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(out/'audit.json',dict(complete=True,workers=rs));print([(r['i'],r['rows']) for r in rs])

