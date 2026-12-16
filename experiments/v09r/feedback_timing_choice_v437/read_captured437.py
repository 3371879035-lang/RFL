"""Reconstruct each issued experiment, purchased signal, bill and all subsequent effects from saved chronological evidence; no simulator calls."""
from field437 import frozen,tickets,bare,BR,mode
from world437 import *
from actor437 import EYE,U
from audit435 import receipt
from concurrent.futures import ProcessPoolExecutor
def eq(x,y):
 if isinstance(x,dict):
  assert set(x)==set(y),(list(x)[:5],list(y)[:5])
  for k in x:eq(x[k],y[k])
 elif x is None or isinstance(x,str):assert x==y
 else:np.testing.assert_allclose(x,y,atol=5e-10,rtol=5e-10)
def by(z):return {int(k):v for k,v in z.items()}
def check_path(p,t,mask,rule):
 assert set(p)=={'mask','obs','before','sub','did','live'} and p['mask']==mask
 obs=by(p['obs']);pre=by(p['before']);sub=p['sub'];did=p['did'];n=len(sub);assert n==len(did) and n<=t and (not p['live'] or n==t)
 assert set(obs)==set(range(n+int(p['live'])))
 for u,req in pre.items():
  if u>=n:continue
  z=req
  for j,(tm,frm,to) in enumerate(rule):
   if u==tm and req==frm and mask&(1<<j):z=to
  assert sub[u]==(obs[u][9] if z<0 else z)
 return obs,n
def extension(p,e):
 n=len(p['sub']);assert p['sub']==e['sub'][:n] and p['did']==e['did'][:n]
 assert all(e['obs'][k]==v for k,v in p['obs'].items())
def signs(v):return np.asarray(v)@EYE
def time_markers(ws):
 clipped={};affected=0;extraobs=0
 if not ws:return {},0,0
 latest=ws[max(ws)]
 for lag,s in ws.items():
  out={'steps':s['steps']}
  for k in ('l','h'):
   z=s[k];last=latest[k];n=len(z['sub']);end=n+int(z['live']);obs=by(z['obs']);pre=by(z['before'])
   assert z['obs']==last['obs'] and z['before']==last['before'] and z['sub']==last['sub'][:n] and z['did']==last['did'][:n]
   assert z['live'] or n==len(last['sub']);assert set(range(end))<=set(obs)
   if lag==max(ws):assert set(obs)==set(range(end)) and all(t<n for t in pre)
   affected+=int(len(obs)>end or any(t>=n for t in pre));extraobs+=len(obs)-end
   out[k]={**z,'obs':{str(t):v for t,v in obs.items() if t<end},'before':{str(t):v for t,v in pre.items() if t<n}}
  clipped[lag]=out
 return clipped,affected,extraobs
def worker(i):
 o=HOME/'field';f=o/f'run_{i}.jsonl.gz';assert dig(f)==rd(o/f'exit_{i}.json')['sha'];bank,k=frozen();rows=[];alias_cases=alias_paths=excess=0
 with gzip.open(f,'rb') as fp:
  line=iter(map(json.loads,fp));tag=lambda n: next_tag(n,line);first=tag('source');assert first[0]==i and first[2]==[m['selected']['sha'] for m in bank.fit['members']]
  for k0,root in line:
   assert k0=='root';q=root['q'];r=q['r'];g=q['g'];assert r[0][0]<r[1][0] and not q['original']['bit']&g
   for t,v in enumerate(root['ties']):
    assert v['t']==t and V[receipt(v,r,g)[1][3]]==0 and q['ties'][t]==[v['ctrl']['0']['bit'],v['ctrl']['3']['bit'],v['ref']['bit']]
   x=e.packx(q['original'],r,g,q['ties']);np.testing.assert_array_equal(q['x'],x);s=bank.scene(x,k);d,crit=s.initial();v0=bare(s);a,b=ED[d];eq(dict(d=d,choice_score=crit,bare=v0),tag('first_issued'))
   m0,base,p0,p1=tag('first_receipt');t,fr,to=r[d//2];lo,nl=check_path(p0,t+1,a,r);hi,nh=check_path(p1,t+1,b,r)
   assert p0['sub'][:t]==p1['sub'][:t] and p0['did'][:t]==p1['did'][:t] and all(hi[j]==v for j,v in lo.items() if j<=t)
   reached=nl>t;trigger=reached and p0['sub'][t]==fr;chg=reached and p0['did'][t]!=p1['did'][t];key=0 if not reached else 1 if not trigger else 3 if chg else 2
   xl=lo.get(t+1);xh=hi.get(t+1);flag=int(xl is not None)+2*int(xh is not None);flag+=int(flag==3 and xl[1:9]!=xh[1:9])
   assert m0==5*key+flag and base==nl+nh;s.first(d,m0);sel,qq,sc=tickets(s,q);eq(dict(dec=sel,questions=qq,score=sc),tag('all_questions_before_reading'))
   got=tag('bought');extra={};z={};need=set(sel.values())|{PR+v0-1,PR+2};nf=got['new'];assert nf['t']==11;sl,cf,pr=receipt(nf,r,g);ws,changed,nextra=time_markers(by(got['wait']));alias_cases+=bool(changed);alias_paths+=changed;excess+=nextra;inc={}
   for ix in sorted(need):
    if ix<WAIT:
     dt=LAGS[ix//SC];w=ws[dt];p,pb=w['l'],w['h'];xl2,nl2=check_path(p,t+dt,a,r);xh2,nh2=check_path(pb,t+dt,b,r);extension(p0,p);extension(p1,pb);at=xl2.get(t+dt);bt=xh2.get(t+dt);col=ix%SC
     if at is None or bt is None:tok=int(at is not None)+2*int(bt is not None)
     elif col==8:tok=4+int(at[1:9]!=bt[1:9])
     else:tok=4+int(np.sign(bt[col+1]-xh2[t][col+1]))
     z[ix]=tok;extra[ix]=nl2+nh2-base;assert w['steps']==nl2+nh2
    elif ix<PR:ed=EDGEQ[ix-SW];z[ix]=sl[ed]//12;extra[ix]=pr(ED[ed])
    else:z[ix]=cf[ix-PR+1];extra[ix]=pr((0,ix-PR+1))
   assert by(got['z'])==z and by(got['extra'])==extra
   states={};noms={};fo={};nom=tag('nominated_before_whole')
   for nm in BR:
    if nm=='repeat':noms[nm]=3;continue
    if nm=='ordinary':wa,nn=s.update(s.prior,s.nn,v0,z[PR+v0-1])
    else:ix=sel[nm];wa,nn=s.observe(ix,z[ix],nm=='masked',nm=='alive_only')
    states[nm]=(wa,nn);noms[nm]=s.nominate(wa,nn)[0];fo[nm]=s.forecast(wa,nn).tolist()
   eq(dict(nom=noms,fore=fo),nom);cr=tag('independent_whole_bought');assert cr['raw']['t']==12;_,c,pc=receipt(cr['raw'],r,g);assert by(cr['c'])==c and set(c)==set(noms.values())
   rawlock=tag('locked');locks={}
   for nm in BR:
    ix=sel.get(nm,PR+v0-1 if nm=='ordinary' else PR+2);v=noms[nm];paid=extra[ix]+pc((0,v))+(0 if nm in ('ordinary','repeat') else base);cnt=3+3*(ix>=WAIT)+2*(nm not in ('ordinary','repeat'))
    if nm=='repeat':act=3 if U[z[ix]]+U[c[v]]>0 else 0;dist=None
    else:
     wa,nn=states[nm];ww,nn2=s.update(wa,nn,v,c[v]);act=s.leave(ww,nn2,v);dist=s.forecast(ww,nn2).tolist()
    expected=dict(act=act,p=dist,steps=paid,paths=cnt,nom=v);eq(expected,rawlock[nm]);de=cr['raw']['ctrl'];own_full=[de['0']['bit'],de[str(v)]['bit']]
    if ix>=WAIT:
     ms=ED[EDGEQ[ix-SW]] if ix<PR else (0,ix-PR+1);own_full.extend(nf['ctrl'][str(m)]['bit'] for m in ms)
    locks[nm]=dict(q=ix,z=z[ix],act=act,nom=v,confirm=c[v],paid=paid,extra=extra[ix],paths=cnt,full_failed=sum(not u&g for u in own_full),full_own=len(own_full),p=signs(dist).tolist() if dist is not None else None)
   held=[];timeline=[];ahead=sel['wait_only']
   for tt in range(40,88):
    raw,ed,cy=tag('held');assert raw['t']==tt and set(raw['ctrl'])=={'0','1','2','3'};ec,cc,_=receipt(raw,r,g);assert ed==[ec[j] for j in range(4)] and cy==[cc[v] for v in (1,2,3)];held.append(cy)
    if ahead<WAIT:
     l1,h1=raw['ctrl'][str(a)],raw['ctrl'][str(b)];dz=LAGS[ahead//9];ln=len(l1['sub']);hn=len(h1['sub']);ob=lambda v,x: v['tr'][x][0] if x<len(v['sub']) else None
     mtest=birth(l1['sub'][t] if ln>t else None,fr,l1['tr'][t][2] if ln>t else None,h1['tr'][t][2] if hn>t else None,ob(l1,t+1),ob(h1,t+1));zz=reading(ob(h1,t),ob(l1,t+dz),ob(h1,t+dz))[ahead%SC]
     timeline.append([mtest,zz,int(EFFECT[ec[d]//12])])
   assert tag('end')==q['root'];rows.append(dict(root=q['root'],source=[q['i'],q['k'],q['w'],q['h']],r=r,d=d,m=m0,base=base,sc=sc,qs=qq,locks=locks,fo={nm:signs(v).tolist() for nm,v in fo.items()},before=signs(s.forecast(s.w,s.nn)).tolist(),prior=signs(s.forecast(s.prior,s.nn)).tolist(),held=held,timeline=timeline,x=x.tolist()))
 assert len(rows)==rd(o/f'exit_{i}.json')['counts']['enrolled'];dest=o/f'read_{i}.json.gz'
 with gzip.open(dest,'xt',encoding='utf8',compresslevel=2) as h:h.write(enc(rows))
 return dict(i=i,n=len(rows),sha=dig(dest),alias_cases=alias_cases,alias_paths=alias_paths,excess_obs=excess,roots=list({z['root'] for z in rows}))
def next_tag(t,seq):
 k,v=next(seq);assert k==t,(k,t);return v
def main():
 o=HOME/'field';assert rd(o/'done.json')['complete']
 with ProcessPoolExecutor(8) as p:rows=list(p.map(worker,range(8)))
 his=np.load(HOME/'fit'/'all_id.npy');roots=set.union(*(set(r.pop('roots')) for r in rows));assert not roots.intersection(his.tolist())
 wr(o/'readback.json',dict(complete=True,parts=rows,roots=len(roots),historical=len(his),overlap=0,source=dig(Path(__file__)),first_reader=dig(HOME/'readback437.py'),first_log=dig(HOME/'readback.log')))
if __name__=='__main__':main()

