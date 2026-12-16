"""Independent raw-receipt audit of conditional explanation hypotheses; pure NumPy, no actor, learner or simulator import."""
from pathlib import Path
from collections import Counter,defaultdict
import gzip,json,sys,numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def u(r,b,g):return -1 if r&~b else int(bool((b&~r)&g))
def read(p):
 with gzip.open(p,'rt',encoding='utf8') as f:return list(map(json.loads,f))
def independent_design(menu):
 K={};can=[]
 for i,x in enumerate(menu):can.append(K.setdefault(tuple(x),i))
 H=np.zeros((4,7))
 for i,pairs in enumerate([[(2,1)],[(3,1)],[(4,2),(1,3)],[(6,5)]]):
  for a,b in pairs:H[i,can[a]]+=1;H[i,can[b]]-=1
 good=[]
 for i,h in enumerate(H):
  if not np.any(h) or any(np.array_equal(h,g) or np.array_equal(h,-g) for g in H[good]):continue
  good.append(i)
 return can,H,good
def upd(m,C,R,d,y):
 cv=C@d;var=float(d@(C+R)@d);return m+cv*(y-d@m)/var,C-np.outer(cv,cv)/var
def means(rows,fun):return {k:float(np.mean([fun(x,k) for x in rows])) for k in rows[0]['val']}
def sub(rows):
 if not rows:return {}
 names=list(rows[0]['val'])
 def get(t,key):return float(np.mean([x[key][t] for x in rows]))
 agg={n:{v:get(n,v) for v in ('val','loss1','loss2','rawloss1','rawloss2','moved','newaction','terminal_change')} for n in names}
 for n in names:
  for v in ('loss1','loss2','val'):
   delta=np.array([x[v][n]-x[v]['exact_uniform'] for x in rows]);agg[n][v+'_vs_uniform']=[float(delta.mean()),int((delta>1e-10).sum()),int((delta< -1e-10).sum()),int((np.abs(delta)<=1e-10).sum())]
 out={'n':len(rows),'initial_loss':float(np.mean([x['initial'] for x in rows])),'initial_raw':float(np.mean([x['initial_raw'] for x in rows])),'roles':agg}
 for n in ('explanation','practical','covariance'):
  best=[x['top'][n] for x in rows];out[n+'_top']={'nonzero_realized':sum(z[2]!=0 for z in best),'same_sign':sum(z[1]*z[2]>0 for z in best),'n':len(best)}
 out['nontrivial']=[sum(x['nr']>1 for x in rows),sum(x['nu']>1 for x in rows)]
 return out
def main():
 inp=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();assert j(inp/'exit.json')['complete'];C=j(inp/'start.json');S=C['cfg']['sources'];rows=[];nes=Counter();cost=Counter();up=Counter();seen=set();names=C['sp']['methods'];count=0
 with gzip.open(out/'audited_cases.jsonl.gz','xt',encoding='utf8',compresslevel=1) as of:
  for i in S:
   for path in sorted((inp/str(i)).glob('*_blind')):
    wave=int(path.name.split('_')[0]);dat=read(path/'paths.jsonl.gz');qc=j(path/'extras.json');ct=Counter();up.update(qc['up'])
    for k in 'UT':
     raw={};ref={};timeline=defaultdict(dict);which={}
     for ti,v in enumerate(dat):
      if v[0]!=k:continue
      s,op=v[1:3]
      if op=='episode':raw[v[3]]=v;ct.update(episodes=1,steps=len(v[9]));which[v[3]]=ti
      if op=='ref':ref[v[3]]=v;ct.update(episodes=1,refs=1,steps=len(v[6][8]));which[v[3]]=ti
      if op in ('start_whole','q','lock','observation'):timeline[v[3]][op]=(ti,v)
      if op in ('nom','confirm'):timeline[v[3]][(op,v[4])]=(ti,v)
     for z in j(path/(k+'_trials.json')):
      h=z['h'];rt=z['rt'];g=z['g'];key=i,k,rt;assert key not in seen;seen.add(key);lin=timeline[h];org=raw[z['normal']];assert org[4:8]==[h,-1,z['menu'][0],None] and org[8]==z['bit'] and lin['start_whole'][0]<which[z['normal']]<lin['observation'][0];failed=not bool(org[8]&g);assert ('q' in lin)==('qs' in z)==failed;nes[k]+=1
      if not failed:continue
      c,H,ix=independent_design(z['menu']);assert c==z['alias'] and np.flatnonzero(z['mask']).tolist()==ix;V=np.eye(7);m,A,R=map(np.array,[z['m'],z['C'],z['R']]);pairs=z['pairs'];menu=z['menu'];ident=np.array([a for a in range(7) if c[a]==a and a!=0]);Y=np.asarray(z['table']);ids=z['receipts'];GG=Y[2:]@H.T;g0=H@m;G=GG.mean(0);HH=len(GG)//2
      def ms(v):return float(((v-GG[:HH].mean(0))*(v-GG[HH:].mean(0)))[ix].mean())
      def rs(v):return float(((v-G)**2)[ix].mean())
      def verify(s):
       rr=ref[s[0]];t=rr[5];assert rr[4]==h
       for j,sid in enumerate(s[1:]):
        v=raw[sid];r=rr[6][7];assert v[4:8]==[h,t,menu[j],None] and Y[t,j]==u(r,v[8],g) and v[9][:4]==org[9][:4] and v[9][4][:2]==org[9][4][:2] and s[j+1]==s[c[j]+1]
      for t,ls in enumerate(ids):verify(ls);assert ref[ls[0]][5]==t
      allv={f:[] for f in ('val','loss1','loss2','rawloss1','rawloss2','moved','newaction','terminal_change')};dct={f:{} for f in allv};top={};detail={};keepers=[]
      def calc(q,masked):
       a,b=pairs[q];d=V[a]-V[b];yp=Y[0,a]-Y[0,b];mm,AA=(m,A) if masked else upd(m,A,R,d,yp);p=int(ident[np.argmax(mm[ident])]);d2=V[p]-V[0];yp2=Y[1,p]-Y[1,0];mz,_=upd(mm,AA,R,d2,yp2);keep=int(p if mz[p]>mz[0] else 0);n1=H@mm;n2=H@mz;future_phys=sum(raw[st[keep+1]][9]!=raw[st[1]][9] for st in ids[2:])/len(GG);return p,keep,n1,n2,[float((Y[2:,keep]-Y[2:,0]).mean()),ms(n1),ms(n2),rs(n1),rs(n2),float(np.abs(n1-g0)[ix].mean()),future_phys,float(np.mean(Y[2:,keep]!=Y[2:,0]))]
      for q in range(len(pairs)):
       p,v,_,__,vals=calc(q,False);keepers.append(v)
       for key,vv in zip(allv,vals):allv[key].append(vv)
      for n in names:
       q=z['qs'][n];a,b=pairs[q];p,v,p1,p2,vals=calc(q,n=='confirm_only');assert p==z['nom'][n] and v==z['kept'][n] and np.allclose(p1,z['post1'][n],atol=1e-8) and np.allclose(p2,z['post2'][n],atol=1e-8);ni,nr=lin['nom',n];ci,cr=lin['confirm',n];assert nr[5:]==[ids[0][0],ids[0][a+1],ids[0][b+1],p] and cr[5:]==[ids[1][0],ids[1][p+1],ids[1][1],v];assert lin['q'][0]<min(which[t] for t in nr[5:8])<=max(which[t] for t in nr[5:8])<ni<min(which[t] for t in cr[5:8])<=max(which[t] for t in cr[5:8])<ci<lin['lock'][0]<min(which[s] for s in ids[2]);assert lin['lock'][1][4][n]==v
       for key,vv in zip(allv,vals):dct[key][n]=vv
       big=ix[int(np.argmax(np.abs(p1[ix])))];top[n]=[int(big),float(p1[big]),float(G[big])];detail[n]=[pairs[q],int(Y[0,a]-Y[0,b]),p,int(Y[1,p]-Y[1,0]),v,p1.tolist(),p2.tolist()]
      assert z['qs']['explanation']==np.argmax(z['weights_score']) and z['qs']['practical']==np.argmax(z['practical']) and z['qs']['covariance']==np.argmax(z['covariance'])
      for key,vs in allv.items():dct[key]['exact_uniform']=float(np.mean(vs))
      row=dict(source=i,k=k,w=wave,root=rt,goal=g,bit=z['bit'],menu=menu,coords=ix,prior=g0.tolist(),target=G.tolist(),initial=ms(g0),initial_raw=rs(g0),top=top,detail=detail,nr=len(set(keepers)),nu=len(set(allv['val'])),**dct);of.write(json.dumps(row,separators=(',',':'))+'\n');rows.append(row)
    assert dict(ct)==qc['main'];cost.update(ct);count+=1
 agg=sub(rows);rr={str(i):{k:sub([x for x in rows if x['source']==i and x['k']==k]) for k in 'UT'} for i in S}
 (out/'evidence.json').write_text(json.dumps(dict(agg=agg,bytrack={k:sub([x for x in rows if x['k']==k]) for k in 'UT'},bysource=rr,panels=count,normal=nes,paid=cost,upstream=up),separators=(',',':')),encoding='utf8');print('Matched',count,'panels;',dict(nes),'normal;',len(rows),'failures; first MSE/terminal gain versus exact uniform:',[(n,agg['roles'][n]['loss1_vs_uniform'][0],agg['roles'][n]['val_vs_uniform'][0]) for n in names])
if __name__=='__main__':main()

