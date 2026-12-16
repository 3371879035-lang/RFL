"""Audit chronology, paid raw evidence, scalar/factual design entries and held outcomes without using actor or training imports."""
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np,sys,json,gzip
P=Path(__file__).resolve().parent;NAMES=('original_scalar','calibrated_scalar','real_facts','matched_capacity_placebo')
def j(p):return json.loads(p.read_bytes())
def u(ref,bit,g):return -1 if ref&~bit else int(bool((bit&~ref)&g))
def rep(o):
 tr=o[9][4:];req=np.asarray(o[10][4:]);s=np.array([v[0] for v in tr]);xs=np.eye(4);d=np.asarray([v[2] for v in tr]);n=np.asarray([v[1] for v in tr]);return np.hstack([np.arcsinh(s[-1])/2,np.arcsinh(s.mean(0))/2,np.arcsinh(np.ptp(s,axis=0))/2,xs[req].mean(0),xs[d].mean(0),np.mean(req!=d),np.mean(n!=d),len(d)/14])
def sub(z):
 if not z:return {'n':0}
 modes=list(NAMES);result={}
 for n in modes:
  v={}
  for vname in ('mse','risk','gain','deployed_trace_change','cost_steps'):
   v[vname]=float(np.mean([d[vname][n] for d in z]))
  result[n]=v
 for control in ('original_scalar','calibrated_scalar','matched_capacity_placebo'):
  key='fact_vs_'+control;stat={}
  for metric in ('mse','risk','gain'):
   d=np.array([x[metric]['real_facts']-x[metric][control] for x in z]);stat[metric]=[float(d.mean()),int(np.sum(d>1e-9)),int(np.sum(d< -1e-9)),int(np.sum(np.abs(d)<=1e-9))]
  stat['nom_different']=sum(x['nom']['real_facts']!=x['nom'][control] for x in z);stat['keep_different']=sum(x['kept']['real_facts']!=x['kept'][control] for x in z);stat['truly_executed_different']=sum(x['delta_paths'][control] for x in z);result[key]=stat
 return dict(n=len(z),roles=result)
def main():
 root=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();cfg=j(root/'start.json');assert j(root/'exit.json')['complete'];wire=cfg['cfg']['sources']==[3];tu=P/('receipt_tuition_wire2' if wire else 'receipt_tuition1');all=[];ctot=Counter();cup=Counter();nor=Counter();seen=set()
 with gzip.open(out/'cases.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for i in cfg['cfg']['sources']:
   for ds in sorted((root/str(i)).glob('*_blind')):
    w=int(ds.name.split('_')[0]);cc=Counter();pc=j(ds/'counts.json');cup.update(pc['up'])
    with gzip.open(ds/'paths.jsonl.gz','rt',encoding='utf8') as g:dat=list(map(json.loads,g))
    for k in 'UT':
     raw={};rr={};at={};st=defaultdict(dict)
     for l,row in enumerate(dat):
      if row[0]!=k:continue
      v=row[2]
      if v=='episode':raw[row[3]]=row;at[row[3]]=l;cc.update(episodes=1,steps=len(row[9]))
      elif v=='ref':rr[row[3]]=row;at[row[3]]=l;cc.update(episodes=1,refs=1,steps=len(row[6][8]))
      elif v in ('start','observed','q','nom','keep'):st[row[3]][v]=[l,row]
     with np.load(tu/f'{i}{k}.npz') as ar:weights=[ar[f'w{z}'] for z in range(3)]
     for z in j(ds/(k+'_records.json')):
      h=z['h'];g=z['g'];rt=z['rt'];assert (i,k,rt) not in seen;seen.add((i,k,rt));nor[k]+=1;origin=raw[z['original']];times=st[h];mnu=z['menu'];assert origin[4:8]==[h,-1,mnu[0],None] and z['bit']==origin[8] and times['start'][0]<at[z['original']]<times['observed'][0];fail=not bool(origin[8]&g);assert ('pred' in z)==('q' in times)==fail
      if not fail:continue
      a,b=z['pair'];ref,ll,rr0=z['first'];l=raw[ll];r=raw[rr0];assert l[4:8]==[h,0,mnu[a],None] and r[4:8]==[h,0,mnu[b],None] and rr[ref][4:6]==[h,0];dy=u(rr[ref][6][7],l[8],g)-u(rr[ref][6][7],r[8],g);assert dy==z['dy'] and times['q'][0]<min(at[x] for x in (ll,rr0,ref))<=max(at[x] for x in (ll,rr0,ref))<times['nom'][0]
      ls=l[9][4:];rs=r[9][4:];L=min(len(ls),len(rs));dq=[ls[t]!=rs[t] for t in range(L)];req=[l[10][t+4]!=r[10][t+4] for t in range(L)];fact=np.r_[rep(l)-rep(r),sum(dq)/L,sum(req)/L,(dq.index(True)+1)/(L+1) if any(dq) else 0.,len(ls)!=len(rs)];assert np.allclose(fact,times['nom'][1][-1])
      m,C,R=map(np.array,(z['prior'],z['C'],z['R']));d=np.eye(7)[a]-np.eye(7)[b];v=C@d;va=d@(C+R)@d;mu=d@m;pc0=C-np.outer(v,v)/va;post=m+v/va*(dy-mu);ca=np.asarray(z['idx']);ix=np.flatnonzero(np.arange(7)==ca)[1:];row=np.r_[1.,dy,dy==0,abs(dy),mu,dy-mu,d@v,va,np.eye(7)[a],np.eye(7)[b],m-m[0],v/va,post-post[0],ca==np.arange(7)];pl=np.tanh(row@(np.random.default_rng(402451).normal(size=(len(row),len(fact)))/np.sqrt(len(row))));pred=[post]
      for ff,be in zip((row,np.r_[row,fact],np.r_[row,pl]),weights):
       t=ff@be;pred.append(post+t-t[0])
      Y=np.array(z['table']);refs=z['ids'];assert np.all(Y==Y.astype(int))
      for t,rsids in enumerate(refs,2):
       assert rr[rsids[0]][4:6]==[h,t] and min(at[x] for x in rsids)>times['keep'][0];rf=rr[rsids[0]][6][7]
       for n,sid in enumerate(rsids[1:]):v2=raw[sid];assert v2[4:8]==[h,t,mnu[n],None] and Y[t-2,n]==u(rf,v2[8],g) and v2[9][:4]==origin[9][:4] and v2[9][4][:2]==origin[9][4][:2]
      actual=Y[:,ix]-Y[:,:1];nH=len(Y)//2;mse={};risk={};gain={};phys={};steps={};detail={};ns=z['nom'];kp=z['kept']
      for n,pp in zip(NAMES,pred):
       assert np.allclose(pp,z['pred'][n]);p=ns[n];assert p==ix[np.argmax(pp[ix])];sd=z['rs'][n];sref,snom,sbase=sd;assert rr[sref][4:6]==[h,1] and raw[snom][4:8]==[h,1,mnu[p],None] and raw[sbase][4:8]==[h,1,mnu[0],None] and times['nom'][0]<min(at[s] for s in sd)<=max(at[s] for s in sd)<times['keep'][0];rsbit=rr[sref][6][7];z2=u(rsbit,raw[snom][8],g)-u(rsbit,raw[sbase][8],g);assert z2==z['delta'][n];d2=np.eye(7)[p]-np.eye(7)[0];vz=pp+(pc0@d2)*(z2-d2@pp)/(d2@(pc0+R)@d2);s=kp[n];assert s==(p if vz[p]>vz[0] else 0);pcorr=pp[ix]-pp[0];mse[n]=float(np.mean((pcorr-actual.mean(0))**2));risk[n]=float(np.mean((pcorr-actual[:nH].mean(0))*(pcorr-actual[nH:].mean(0))));gain[n]=float((Y[:,s]-Y[:,0]).mean());phys[n]=sum(raw[v[s+1]][9]!=raw[v[1]][9] for v in refs)/len(refs);steps[n]=len(rr[ref][6][8])+sum(len(raw[v][9]) for v in [ll,rr0,snom,sbase])+len(rr[sref][6][8]);detail[n]=[float(pp[p]-pp[0]),p,z2,s]
      pd={n:sum(raw[v[kp[n]+1]][9]!=raw[v[kp['real_facts']+1]][9] for v in refs) for n in NAMES};case=dict(source=i,k=k,w=w,root=rt,goal=g,start_bit=z['bit'],menu=mnu,first=[a,b],dy=dy,trace_changed=l[9]!=r[9],request_changed=l[10]!=r[10],terminal_pair=[l[8],r[8]],phys_disagreement_fraction=sum(dq)/L,nom=ns,kept=kp,detail=detail,delta_paths=pd,mse=mse,risk=risk,gain=gain,deployed_trace_change=phys,cost_steps=steps);all.append(case);f.write(json.dumps(case,separators=(',',':'))+'\n')
    assert cc==Counter(pc['main']);ctot.update(cc)
 summary={'all':sub(all),'zero_score':sub([x for x in all if x['dy']==0]),'zero_distinct':sub([x for x in all if x['dy']==0 and x['trace_changed']]),'zero_identical':sub([x for x in all if x['dy']==0 and not x['trace_changed']]),'nonzero':sub([x for x in all if x['dy']!=0]),'bytrack':{k:sub([x for x in all if x['k']==k]) for k in 'UT'},'bysource':{str(i):sub([x for x in all if x['source']==i]) for i in cfg['cfg']['sources']},'normal':nor,'paid':ctot,'up':cup}
 (out/'evidence.json').write_text(json.dumps(summary,separators=(',',':')),encoding='utf8');print(dict(nor),len(all),'blind failed; zero utility with actual trace difference',summary['zero_distinct']['n'],'factual vs matched scalar on all',summary['all']['roles']['fact_vs_calibrated_scalar'])
if __name__=='__main__':main()

