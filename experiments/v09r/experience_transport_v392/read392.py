"""Read plans against physical native events, re-score proper target predictions and check the charged inquiry budget. No rerolls."""
from common392 import *
from program391 import livefeatures
from concurrent.futures import ProcessPoolExecutor
import argparse
def gz(p):
 with gzip.open(p,'rt',encoding='utf8') as f:return list(map(json.loads,f))
def add(c,**info):c.update({k:int(v) for k,v in info.items()})
def sgn(a):return int(a>0)-int(a<0)
def source(arg):
 r,i,c,en=arg;p=r/str(i);cost=Counter();Q=defaultdict(Counter);P=defaultdict(Counter);cmp=defaultdict(Counter);E0=defaultdict(Counter);phys=Counter();sel=js(p/'whole_before_blind.json');marks=Counter();ex={};credit=Counter();selverify={};physmap=defaultdict(Counter);fitseen=defaultdict(set);juryseen=defaultdict(set);slatecheck=Counter();rules=defaultdict(Counter)
 for ph,n in [('practice',en['waves']),('trial',1),('blind',c['blind_panels'])]:
  for j in range(n):
   pr=ph=='practice';d=p/f'{j:03}_{ph}';b=arr(d/'before_scout.npz');o=arr(d/'before_tests.npz');issued=js(d/'issued.json');facts=js(d/'fact_tickets.json');result=js(d/'result.json');part=result['part'];pf={tuple(k):(ob,s,e) for k,ob,s,e in gz(d/'public_receipts.jsonl.gz')};N={tuple(k):(bb,tr,rc) for k,bb,tr,rc in gz(d/'native.jsonl.gz')};used=set();cost.update(result['cost']);assert len(N)==result['cost']['physical_routes'] and sum(len(v[1]) for v in N.values())==result['cost']['physical_terminal_steps'] and sum(len(v[1]) for v in pf.values())==result['cost']['physical_prefix_steps'];phys.update(routes=len(N),steps=sum(len(v[1]) for v in N.values()),preview_steps=sum(len(v[1]) for v in pf.values()))
   for ky,(bb,tr,rc) in N.items():
    assert ky[0]>=c['starts'][ph] and len(tr)<=c['max_horizon']
    if ky[:-1] in pf:
     ob,ss,ee=pf[ky[:-1]];assert [v[0]+[v[1]] for v in tr[:4]]==ob[:4] and [v[1] for v in rc[:4]]==ss and [v[2] for v in rc[:4]]==ee
     if len(ob)==5:assert ob[4]==tr[4][0]+[tr[4][1]] and rc[4][1]==(ob[4][9] if ky[-1]<0 else ky[-1])
   for k in K:
    t=k+'_';ids=b[t+'ids'];ab=b[t+'ab'];u=b[t+'u'];ky=b[t+'ky'];g=b[t+'g'];role=b[t+'role'];inc=o[t+'inc'];x=o[t+'x'];ok=o[t+'ok'];nom=o[t+'nom'];pool=len(ids)
    for h in range(pool):
     prefix=tuple(ky[h])+(ab[h,u[h]],);ob,ss,ee=pf[prefix];assert ok[h]==(len(ob)==5)
     if ok[h]:
      assert nom[h]==ob[-1][9] and np.array_equal(x[h,len(PRE_NAMES):len(PRE_NAMES)+len(LIVE_NAMES)],livefeatures(ob[3],ob[4],ss[-1],ee[-1]))
    checked={};results={}
    for a in ARMS:
     nm=k+'/'+a;tag=t+a+'_';fi=facts[nm];pl=issued[nm];oo=fi['paid'];ii=np.array([v['h'] for v in oo],int);assert len(ii)==len(set(ii));cards=fi['cards'];order=pl['plans'];other=pl['mode']!='ordinary';m=Q[part+'/'+nm];m.update(pool=pool,opportunities=int(ok.sum()),n=len(oo),units=len(cards))
     if pr:assert pl['opening']==credit[nm]+c['credit']-4*pool;credit[nm]=pl['opening']
     readout={};actualcost=0;check_tot=Counter()
     for l,rs in enumerate(cards):
      assert rs['h']==order[l]['h'] and rs['number']==l
      if pr:assert credit[nm]>=len(rs['h'])*(116 if other else 70);credit[nm]-=rs['cost']
     for v in oo:
      h=v['h'];nat=int(u[h]);origin=int(ids[h]);assert int(v['root'])==origin and v['u']==nat and int(g[h])==v['goal'] and int(role[h])==v['role'];key=tuple(ky[h]);ref=key+(ab[h,0],-1);paid={ref};bb=N[ref][0];assert bb==v['B'];outs=[];exes=[]
      for p0 in ([nat,1-nat] if other else [nat]):
       pp=key+(ab[h,p0],);ob=pf[pp][0];arr0=len(ob)==5
       if not arr0:paid.add(pp+(-1,));outs.append([]);exes.append([]);continue
       z=[];ee=[]
       for ar in range(4):
        key0=pp+(-1 if ar==ob[-1][9] else ar,);b0,_,rc=N[key0];assert rc[4][1]==ar;paid.add(key0);z.append(b0);ee.append(rc[4][2])
       outs.append(z);exes.append(ee)
      assert v['bn']==outs[0] and v['bf']==(outs[1] if other else []) and v['terminal_steps']==sum(len(N[kk][1]) for kk in paid) and v['nroutes']==len(paid) and v['other_prefix']==(4 if other else 0);used.update(paid);actualcost+=v['terminal_steps']+v['other_prefix'];gg=int(g[h]);yn=yscore(bb,np.array(outs[0]),gg);yf=yscore(bb,np.array(outs[1]),gg) if other and outs[1] else None;readout[h]=(yn,yf);inc0=int(inc[h]);own=int(yn[inc0]);Fc=o[tag+'cur_pred'][h];C=o[tag+'cur_cmd'][h];new=int(o[tag+'cur_action'][h]);kept=int(o[tag+'kept_action'][h]);which=int(o[tag+'cur_which'][h]);assert C[which]==new and C[0]==inc0 and all(Fc[a0,int(C[a0+1])]==Fc[a0].max() for a0 in range(len(Fc)))
      check_tot.update(new=int(yn[new]),old=int(yn[kept]),own=own)
      if part=='discover':fitseen[nm].add(origin)
      elif part=='jury':juryseen[nm].add(origin)
      dn=yn[:,None]-yn;up4=np.triu(np.ones((4,4),bool),1);strict=False;interaction=False
      if yf is not None:
       df=yf[:,None]-yf;strict=bool(np.any(dn*df<0));interaction=bool(np.any(dn!=df));add(m,complete_pair=1,any_interaction=interaction,any_strict=strict,natural_var=bool(np.ptp(yn)),other_var=bool(np.ptp(yf)))
       if ph=='blind' and a=='ask':
        physical=physmap[k]
        for ia,ib in zip(*np.where(up4)):
         ee0=[exes[0][ia],exes[0][ib]];ee1=[exes[1][ia],exes[1][ib]];change=bool(dn[ia,ib]!=df[ia,ib]);sr=bool(dn[ia,ib]*df[ia,ib]<0)
         add(physical,edges=1,modified=change,same_exe_modified=change and ee0==ee1,one_collapsed_modified=change and ((ee0[0]==ee0[1])!=(ee1[0]==ee1[1])),strict=sr,strict_same_exe=sr and ee0==ee1)
      if ph in ('trial','blind'):
       vals=dict(zip(EX,map(int,C)));vals.update(cur=new,kept=kept);nats='raw' if role[h] else 'main'
       if ph=='blind':vals['selected']=vals[sel[nm]]
       for mode,act in vals.items():
        val=int(yn[act]);delta=val-own
        for suffix in ('', '/'+nats):
         add(P[ph+'/'+nm+'/'+mode+suffix],n=1,net=val,safe=val>0,lost=val<0,changed=act!=inc0,same_effect=act!=inc0 and val==own,help=delta>0,hurt=delta<0,relative=delta,missed=int(yn.max())>val)
       for i0,me in enumerate(EX[1:]):
        dd0=cent(yn);mse=float(((Fc[i0]-dd0)**2).mean());z=E0[ph+'/'+nm+'/'+me];z['n']+=1;z['sq']+=mse;z['pair_correct']+=int(((np.sign(Fc[i0,:,None]-Fc[i0])==np.sign(dn))&up4&(dn!=0)).sum());z['effective_pairs']+=int(((dn!=0)&up4).sum())
        if yf is not None:
         rev=(df*dn<0)&up4;z['strict']+=int(rev.sum());z['strict_right']+=int((rev&(np.sign(Fc[i0,:,None]-Fc[i0])==np.sign(dn))).sum())
       if ph=='blind':
        for aa,uu in [('scope','reuse'),('paired_net','reuse'),('cur','reuse'),('cur','natural_net'),('cur','own')]:
         ca,cb=vals[aa],vals[uu];dx=int(yn[ca]-yn[cb]);cc=cmp[nm+'/'+aa+'>'+uu];add(cc,n=1,changed=ca!=cb,better=dx>0,worse=dx<0,net=dx)
         k0=k+'/'+a+'/'+aa+'>'+uu+('/improved' if dx>0 else '/harm' if dx<0 else '/tie')
         if dx and k0 not in ex:ex[k0]=dict(source=i,panel=j,root=origin,role=nats,goal=gg,slot=nat,natural_request=int(ab[h,nat]),other_request=int(ab[h,1-nat]),inc=inc0,natural_bits=outs[0],other_bits=outs[1] if other else None,natural_executed=exes[0],other_executed=exes[1] if other else None,base=bb,options=vals,chooses=EX[which],estimates=Fc.round(4).tolist())
     assert actualcost==sum(s['cost'] for s in cards)
     for rec in cards:
      q=order[rec['number']];hs=q['h']
      if len(hs)!=2:continue
      h1,h2=hs;assert len(set(hs))==2;ac,bc=q['actions'];l,r0=q['interaction'];va=readout[h1];vb=readout[h2]
      if va[1] is None or vb[1] is None:continue
      def contrast(yy):return int(yy[ac])-int(yy[bc])
      dl=contrast(va[0])-contrast(va[1]);dr=contrast(vb[0])-contrast(vb[1]);sep=q['node']>=0
      if sep:
       assert x[h1,q['field']]<=q['cut']<x[h2,q['field']];rrk=rules[part+'/'+nm];add(rrk,tested=1,directional_gain=sgn(l-r0)==sgn(dl-dr) and dl!=dr,wrong=sgn(l-r0)!=sgn(dl-dr) and dl!=dr,no_difference=dl==dr,strict_pred=l*r0<0,strict_actual=dl*dr<0,strict_both=l*r0<0 and dl*dr<0 and l*dl>0,strict_opposite=l*r0<0 and dl*dr<0 and l*dl<0);rrk[NAMES[q['field']]]+=1
     if pr:
      assert credit[nm]==fi['closing'] and credit[nm]>=0
      if len(cards)<len(order):assert credit[nm]<len(order[len(cards)]['h'])*(116 if other else 70)
     mm=result['marks'].get(nm)
     if mm:assert (mm['new'],mm['own'],mm['old'])==(check_tot['new'],check_tot['own'],check_tot['old'])
     if part=='check':
      updated=result['retained_generations'][nm]==j;assert updated==(check_tot['new']>check_tot['old']);marks[nm+'/checks']+=1;marks[nm+'/adoptions']+=int(updated)
     if ph=='trial':
      choice='own';best=check_tot['own']
      if check_tot['old']>best:best=check_tot['old'];choice='kept'
      if check_tot['new']>best:choice='cur'
      selverify[nm]=choice;assert choice==sel[nm]
     if ph=='blind':results[nm]=(ii,o[tag+'cur_action'][ii],np.array([readout[h][0] for h in ii]))
    if ph=='blind':
     for aa,bb in [('ask','paired'),('ask','ordinary'),('paired','ordinary')]:
      i1,cmd1,yy=results[k+'/'+aa];i2,cmd2,y2=results[k+'/'+bb];assert np.array_equal(i1,i2) and np.array_equal(yy,y2);dval=yy[np.arange(len(yy)),cmd1]-yy[np.arange(len(yy)),cmd2];add(cmp[k+'/'+aa+'>'+bb],n=len(i1),changed=int((cmd1!=cmd2).sum()),better=int((dval>0).sum()),worse=int((dval<0).sum()),net=int(dval.sum()))
   assert used==N.keys()
 assert all(not vals.intersection(juryseen[ky]) for ky,vals in fitseen.items())
 return dict(source=i,cost=cost,physical=phys,query=Q,policies=P,compares=cmp,forecast=E0,mechanism=physmap,conditions=rules,checks=marks,choices=Counter(nm+'/'+v for nm,v in selverify.items()),examples=ex)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=E/('wire1' if w else 'run1');c=js(r/'start.json')['cfg'];en=js(r/'exit.json');assert en['complete'];o=r/'readout';o.mkdir();flat={k:Counter() for k in ('cost','physical','checks','choices')};D={k:defaultdict(Counter) for k in ('query','policies','compares','forecast','mechanism','conditions')};ex={}
 with ProcessPoolExecutor(max_workers=min(6,len(c['sources']))) as pp:
  for z in pp.map(source,[(r,i,c,en) for i in c['sources']]):
   put(o/f"{z['source']}.json",z)
   for k,V in flat.items():V.update(z[k])
   for k,V in D.items():
    for n,v in z[k].items():V[n].update(v)
   for k,v in z['examples'].items():ex.setdefault(k,v)
 for a,b in [('routes','physical_routes'),('steps','physical_terminal_steps'),('preview_steps','physical_prefix_steps')]:assert flat['physical'][a]==sum(t[b] for t in en['totals'].values())
 put(o/'summary.json',dict(**flat,**D,examples=ex))
if __name__=='__main__':main()
