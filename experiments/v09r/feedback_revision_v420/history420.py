from exam420 import *
from read420 import fresh
from audit416 import frames
def run(arg):
 i,out=arg;src=V19/'exam1';seedinfo=read(src/'audit.json')['workers'][i];file=src/'stored'/f'{i}.json.gz';assert sha(file)==seedinfo['sha']
 with gzip.open(file,'rt',encoding='utf8') as f:z=json.load(f)
 cases=[r for r in z if all(a==r['stop'] for route in r['route'] for a in route)];M=oldactor(False);ch=learned(False);V=loader(False);kept=[]
 for w,k in sorted({(r['w'],r['k']) for r in cases}):
  folder=src/'capture'/str(i)/f'window_{w}_{k}';R,_,ms,_=frames(folder,k);z=read(folder/'records.json');seal=next(ix for ix,a in ms if a[0]=='seal19')
  for r in (a for a in cases if a['k']==k and a['w']==w):
   u=r['u'];v=z['rows'][u];rr=R[int(u.split(':')[0])];trace=rr[k,v['first'][0]][0][9];ps=programs(v['opts']);cx,xx=encode(trace,v['g'],v['opts'],ps);root,px,stats=pack(v,cx,xx,ps);inc=int(v['base']>=0);s=r['first'];g=r['receipt'];B=M.prepare(root,px,stats,inc);assert int(M.view(B,inc,[])['bid'][0].argmax())==s and token(v['common19'],r['tar'][s])==g
   card=issue20(M,ch,V,dict(root=root,px=px[:2],stats=stats,inc=inc,s=s,o=g,v=M.view(B,inc,[(s,g)])));j=card['ask'];rel=int(j!=s);assert card['old_null'] and r['picks']['pair']==rel;actual_v=v['second19'][0];o=token(actual_v,r['tar'][j]);assert o==r['obs'][0][rel];ds={n:rt[o] for n,rt in card['routes'].items()};assert ds['old']==card['oldstop'];Y=np.asarray([fresh(rr,k,v,ids,ps,t,seal,'held19') for t,ids in enumerate(v['held19'],24)]);Yh=[Y[:16].mean(0).tolist(),Y[16:].mean(0).tolist()];assert np.allclose(np.array(r['Yhalf'])[:,1:]/16,np.array(Yh)[:,[s,1-s]])
   pp=np.array(card['new_p']);pc=np.array(card['new_c']);xx=np.array(card['old_p']);xc=np.array(card['old_c']);kept.append(dict(i=i,k=k,w=w,u=u,id=r['root'],inc=inc,first=s,asked=j,first_delta=int(DU[g]),second_delta=int(DU[o]),old_pre=((xx[:,None,None]*xc).sum(0)@VAL).tolist(),new_pre=((pp[:,None,None]*pc).sum(0)@VAL).tolist(),old_post=(xc[o]@VAL).tolist(),new_post=(pc[o]@VAL).tolist(),locks=ds,halves=Yh))
 return kept
if __name__=='__main__':
 fit=read(P20/'fit1'/'exit.json');assert fit['complete'];out=P20/'historical';out.mkdir()
 with ProcessPoolExecutor(8) as ex:rows=sum(list(ex.map(run,[(i,out) for i in range(8)])),[])
 with gzip.open(out/'cases.json.gz','xt',encoding='utf8') as f:f.write(encode_json(rows))
 good=lambda x:dict(better=int((x>0).sum()),worse=int((x<0).sum()),tie=int((x==0).sum()),gain=float(x.mean()))
 result={}
 for h,n in [(0,'open'),(1,'supported')]:
  zs=[r for r in rows if r['inc']==h];assert len(zs)==(282 if h==0 else 10);Y=np.c_[np.zeros(len(zs)),np.asarray([r['halves'] for r in zs]).mean(1)];I=np.arange(len(zs));ds={n:np.array([r['locks'][n] for r in zs]) for n in zs[0]['locks']};v={n:Y[I,a+1] for n,a in ds.items()};result[n]=dict(n=len(zs),vs_old={a:dict(changed=int((ds[a]!=ds['old']).sum()),**good(x-v['old'])) for a,x in v.items()},new_vs_mask=good(v['new']-v['new_mask']))
 named=next(r for r in rows if r['id']==462146003674 and r['u']=='20:75');dump(out/'result.json',dict(complete=True,scope='retrospective, V419 cases known to motivate V420; not used to select weights, not another fresh exam',strata=result,named=named,fit=sha(P20/'fit1'/'exit.json'),digest=sha(out/'cases.json.gz')));print(result,named)

