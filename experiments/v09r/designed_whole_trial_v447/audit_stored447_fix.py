from field447 import ARMS,select,dec
from history447 import Archive
from policy447 import Predictor,YV,bysign
from world447 import *
from audit441 import receipt
def ck(a,b):np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-7)
def trainread(job):
 ph,i=job;o=ROOT/ph;sh=rd(o/f'exit_{i}.json');rp=o/f'raw_{i}.jsonl.gz';dp=o/f'data_{i}.npz';assert dig(rp)==sh['raw'] and dig(dp)==sh['npz'];roots=set();ct=Counter();n=0
 with np.load(dp) as f:D={q:f[q] for q in ('rt','b','k','X','d','inc','V','F','a','sa','ca','n','sn','cn','Y','pi','best')}
 with gzip.open(rp,'rb') as f:
  for line in f:
   if not line.startswith((b'["case",',b'["ready",',b'["own_design",',b'["own_trial",',b'["own_normal",',b'["applications",',b'["end",',b'["practiced_decision",',b'["before_normal",')):continue
   tag,v=json.loads(line)
   if tag=='case':src=v;roots.add(src['root']);seen={};ready={};ended={};ap={}
   elif tag=='ready':b,k,s=v;ready[b,k]=s
   elif tag=='own_design':
    b,k,d,top,pi,cert=v;s=ready[b,k];assert len(ready)==4 and s['g'] and (b,k) not in seen
    if ph=='practice':ck(pi,[.2]*5);assert cert is None
    else:
     zz=np.full(5,.06);zz[top]+=.7;ck(pi,zz);assert top==cert['chosen'];ct['guided_explorations']+=int(d!=top)
    seen[b,k]=d;ct['decisions']+=1
   elif tag in ('own_trial','own_normal'):
    if tag=='own_trial':b,k,d,p=v;assert d==seen[b,k] and p['t']==stamp(50,d,src['r']);nm='a'
    else:b,k,p=v;assert p['t']==70 and (b,k,'a') in ended;nm='n'
    s=ready[b,k];assert set(map(int,p['ctrl']))=={s['inc'],s['V']};u,y,c=feature(p,s['inc'],s['V'],src['r'],src['g']);ended[b,k,nm]=(u,y,c);ct[nm+'_billed_steps']+=c
   elif tag=='before_normal':assert (v[0],v[1],'a') in ended and (v[0],v[1],'n') not in ended
   elif tag=='practiced_decision':
    b,k,fin,mu=v;s=ready[b,k];assert (b,k,'n') in ended and fin==dec(mu,s);ct['own_updated_final']+=fin!=s['F']
   elif tag=='applications':
    b,p=v;assert len(ended)==2*len(seen);ss=[ready[b,k] for bb,k in seen if bb==b];needed={v[z] for v in ss for z in ('V','inc')};assert set(map(int,p['ctrl']))==needed and p['t']==150+len(ap.get(b,[]));y={int(v):effect(c['bit'],p['ref']['bit'],src['g']) for v,c in p['ctrl'].items()};ap.setdefault(b,[]).append(y);ct['normal_application_tapes']+=1
   elif tag=='end':
    assert v==src['root'] and len(seen)==sum(int(s['g']) for s in ready.values())
    for (b,k),d in seen.items():
     s=ready[b,k];assert D['rt'][n]==v and [b,k,d,s['V'],s['inc'],s['F']]==[D[z][n] for z in ('b','k','d','V','inc','F')];ck(D['X'][n],s['X']);assert len(ap[b])==24;ck(D['Y'][n],[y[s['V']]-y[s['inc']] for y in ap[b]])
     for name in ('a','n'):
      u,y,c=ended[b,k,name];ck(D[name][n],u);assert y==D['s'+name][n] and c==D['c'+name][n]
     n+=1
    ct['enrolled_cases']+=1
 assert n==sh['n'];return roots,ct
def blindread(i):
 o=ROOT/'blind';shard=rd(o/f'exit_{i}.json');raw=o/f'raw_{i}.jsonl.gz';npz=o/f'data_{i}.npz';assert dig(raw)==shard['raw'] and dig(npz)==shard['npz'];net=Predictor('learned_model');old=Predictor('boot_model');uniformnet=Predictor('random_model');arc=Archive(o/'donors.npz');ct=Counter();phys=[Counter(),Counter()];example={};rt=set();n=-1
 with np.load(npz) as f:D={k:f[k] for k in ('rt','X','d','price','action','codeA','codeN','pA','pN','Y')}
 with gzip.open(raw,'rb') as fp:
  for line in fp:
   if not line.startswith((b'["case",',b'["ready",',b'["yoked_history",',b'["uniform_model_seal",',b'["pre447",',b'["extra447",',b'["before_natural447",',b'["natural447",',b'["sealed447",',b'["future447",',b'["end",')):continue
   tag,v=json.loads(line)
   if tag=='case':n+=1;src=v;assert src['root']==D['rt'][n];rt.add(src['root']);ready={};signed={};uniform={};seen={};expected={};issued=set();done={};bills={};app=[0,0];num=0
   elif tag=='ready':b,k,z=v;ready[b,k]=z;ck(z['X'],D['X'][n,b,k])
   elif tag=='uniform_model_seal':
    b,k,proof=v;z=ready[b,k];UP=uniformnet.propose(np.asarray(z['X'],dtype='f4'),z['V']==z['F']) if z['g'] else None;uniform[b,k]=UP
    if z['g']:assert uniformnet.sign(UP)['map_sha']==proof['map_sha'] and UP['chosen']==proof['chosen']
   elif tag=='yoked_history':
    b,k,donor,wrong=v;z=ready[b,k]
    if z['g'] and donor>=0:
     assert donor in arc.alternatives(k,z) and arc.z['rt'][donor]!=src['root'];q=net.propose(arc.apply(donor,np.asarray(z['X'],dtype='f4')),z['F']==z['V']);assert q['chosen']==wrong;phys[k]['matched_real_donor']+=1
    elif z['g']:assert not arc.alternatives(k,z)
   elif tag=='pre447':
    b,k,ds,sgn,bsg=v;z=ready[b,k];assert len(ready)==4 and not seen;assert ds==D['d'][n,b,k].tolist()
    if z['g']:
     num+=1;P=net.propose(np.asarray(z['X'],dtype='f4'),z['F']==z['V']);BP=old.propose(np.asarray(z['X'],dtype='f4'),z['F']==z['V']);assert ds==select(P,BP,ds[3],net.lock['global_design'],wrong,uniform[b,k]['chosen'])
     for model,q,sg0 in ((net,P,sgn),(old,BP,bsg)):
      sg1=model.sign(q);ck(sg1['under_hypotheses'],sg0['under_hypotheses']);ck(sg1['prior'],sg0['prior']);ck(sg1['gains'],sg0['gains']);assert sg0['map_sha']==sg1['map_sha'];ct['precommitted_forecasts']+=1
    else:P=BP=None;assert sgn is None and bsg is None and ds==[-2]*len(ARMS)
    signed[b,k]=(ds,P,BP)
   elif tag=='extra447':
    b,k,d,p=v;z=ready[b,k];ds,P,BP=signed[b,k];assert len(signed)==4 and d in ds and not (b,k,d) in seen;assert p['t']==stamp(50,d,src['r']) and set(map(int,p['ctrl']))=={z['V'],z['inc']};receipt(p,src['r'],src['g']);u,y,c=feature(p,z['inc'],z['V'],src['r'],src['g']);code=net.symbol(u,y);seen[b,k,d]=(p,code,y,c);ct['issued_whole_receipts']+=1
   elif tag=='before_natural447':
    b,k,pre=v;ds,P,BP=signed[b,k];assert set(x for x in ds if x>=0)=={dd for bb,kk,dd in seen if (bb,kk)==(b,k)};issued.add((b,k));z=ready[b,k];d=ds[4]
    P0_,z0,y0,_=seen[b,k,0];Pd,zd,yd,_=seen[b,k,d]
    if d:
     tm=src['r'][(d-1)//2][0]
     for key in Pd['ctrl']:
      a0=Pd['ctrl'][key];b0=P0_['ctrl'][key];assert a0['tr'][:tm]==b0['tr'][:tm] and a0['sub'][:tm]==b0['sub'][:tm]
     c=phys[k];c['selected_non_natural']+=1;c['public_run_changed']+=Pd['ctrl']!=P0_['ctrl'] or Pd['ref']!=P0_['ref'];c['paired_process_code_changed']+=zd//5!=z0//5;c['paired_terminal_delta_changed']+=yd!=y0
    for j,d0 in enumerate(ds):
     if d0==-2:assert pre[j] is None;continue
     if d0==-1 or j==6:ck(pre[j][1],bysign(P['q1'][0],P['prior']));continue
     Q=BP if j==9 else uniform[b,k] if j==12 else P;dd=0 if j==7 else d0;zc=seen[b,k,d0][1];ck(pre[j][1],bysign(Q['r2'][dd,zc],Q['p1'][dd,:,zc]));ck(pre[j][0],Q['mu1'][dd,zc])
   elif tag=='natural447':
    b,k,p=v;z=ready[b,k];assert len(issued)==num and (b,k) in issued and not (b,k) in expected and p['t']==70;receipt(p,src['r'],src['g']);u,y,c=feature(p,z['inc'],z['V'],src['r'],src['g']);expected[b,k]=(net.symbol(u,y),y,c);ct['independent_natural_receipts']+=1
   elif tag=='sealed447':
    b,k,acts,price,mid=v;z=ready[b,k];ds,P,BP=signed[b,k];assert acts==D['action'][n,b,k].tolist() and price==D['price'][n,b,k].tolist()
    for j,d in enumerate(ds):
     if d==-2:assert acts[j]==mid[j]==z['F'] and price[j]==0;continue
     s,sy,c=expected[b,k];assert s==D['codeN'][n,b,k,j]
     if d==-1:post=P['p1'][0,:,s];cost=c
     else:
      Q=BP if j==9 else uniform[b,k] if j==12 else P;_,w,dy,c1=seen[b,k,d];dd=0 if j==7 else d;cost=c+c1;assert w==D['codeA'][n,b,k,j];post=Q['p2'][dd,w,:,s] if j!=6 else P['p1'][0,:,s];pa=Q['p1'][dd,:,w] if j!=6 else Q['prior'];ck(pa,D['pA'][n,b,k,j])
     ck(post,D['pN'][n,b,k,j]);act=dec(post@YV,z) if j!=8 else dec(sy,z) if sy else dec(dy,z);assert act==acts[j] and cost==price[j]
    lab=str(k)+'_change' if acts[4]!=acts[6] else str(k)
    if z['g'] and ds[4]>0 and lab not in example:
     d=ds[4];_,w,wy,_=seen[b,k,d];sc,sdy,_=expected[b,k];forecast=bysign(P['q1'][d],P['prior']);example[lab]=dict(root=src['root'],branch=b,design=d,when=src['r'][(d-1)//2][0],read=w,read_terminal=wy,natural_read=sc,natural_delta=sdy,trial_candidate_win_given_hypothesis=forecast.reshape(3,-1,5)[:,:,3:].sum((1,2)),trial_tie_given_hypothesis=forecast.reshape(3,-1,5)[:,:,2].sum(1),conditional_prob_of_observed_symbol=forecast[:,w],conditional_prob_of_its_process=forecast.reshape(3,-1,5)[:,w//5].sum(-1),before_mu=P['prior']@YV,after_mu=P['p1'][d,:,w]@YV,after_natural_mu=P['p2'][d,w,:,sc]@YV,entered=z['inc'],candidate=z['V'],old_choice=z['F'],final=acts[4],natural_control=acts[2])
    done[b,k]=True;ct['sealed_route_choices']+=len(acts)
   elif tag=='future447':
    b,p=v;assert len(done)==4 and p['t']==410+app[b];receipt(p,src['r'],src['g']);yy=[effect(p['ctrl'][str(v)]['bit'],p['ref']['bit'],src['g']) for v in range(4)];ck(yy,D['Y'][n,b,app[b]]);app[b]+=1;ct['never_selected_future_tapes']+=1
   elif tag=='end':assert v==src['root'] and app==[48,48];ct['cases']+=1
 assert ct['cases']==shard['n'];return rt,ct,phys,example
def dosecheck(i):
 o=ROOT/'random_practice';z=rd(o/f'exit_{i}.json');r=o/f'raw_{i}.jsonl.gz';p=o/f'data_{i}.npz';prev=ROOT/'trial'/f'data_{i}.npz';assert dig(r)==z['raw'] and dig(p)==z['npz'] and dig(prev)==z['old']
 n=0;ct=Counter()
 with np.load(p) as g,np.load(prev) as h:
  D={k:g[k] for k in ('rt','b','k','d','inc','V','a','sa','ca')};S={k:h[k] for k in ('rt','b','k','d','inc','V','a','sa','ca')};assert np.allclose(g['pi'],.2)
  for k in ('rt','b','k','inc','V','F','X','n','sn','cn','Y'):assert np.array_equal(h[k],g[k])
 with gzip.open(r,'rb') as fp:
  for line in fp:
   tag,v=json.loads(line)
   if tag=='case':_,rt=v
   elif tag=='uniform':
    b,k,d,j,I,V=v;assert [rt,b,k,d,I,V]==[D[x][n] for x in ('rt','b','k','d','inc','V')] and j==n
   elif tag=='new':
    rs,goal,pp=v;assert d!=S['d'][n] and pp['t']==stamp(50,d,rs);receipt(pp,rs,goal);u,dy,c=feature(pp,I,V,rs,goal);ck(u,D['a'][n]);assert dy==D['sa'][n] and c==D['ca'][n];ct['new_receipts']+=1;ct['new_steps']+=c;n+=1
   elif tag=='reuse':
    assert v[0]==n and S['d'][n]==d;ck(D['a'][n],S['a'][n]);assert D['ca'][n]==S['ca'][n] and D['sa'][n]==S['sa'][n];n+=1;ct['actually_shared']+=1
 assert n==z['n'];ct['paired_rows']=n;return ct
def oldroots(ph):
 root=set()
 for f in ph.glob('data_*.npz'):
  with np.load(f) as z:root.update(map(int,z['rt']))
 return root
def main():
 with ProcessPoolExecutor(6) as ex:
  tr=list(ex.map(trainread,[(p,i) for p in ('practice','trial') for i in range(8)]));bl=list(ex.map(blindread,range(8)));dd=list(ex.map(dosecheck,range(8)))
 roots=[set.union(*(q[0] for q in tr[:8])),set.union(*(q[0] for q in tr[8:])),set.union(*(q[0] for q in bl))];before=set()
 for o in [OLD446/'practice_valid',OLD446/'blind',OLD446/'repeat_field',V445/'practice_b',V445/'blind']:before.update(oldroots(o))
 for p in (OLD446/'factual').glob('choices_*.jsonl.gz'):
  with gzip.open(p,'rb') as f:before.update(json.loads(v)['rt'] for v in f)
 assert not any(u&before for u in roots) and not any(u&v for i,u in enumerate(roots) for v in roots[i+1:]);timeline=[]
 for name in ('practice','boot_model','trial','learned_model','random_practice','random_model','blind'):
  st=rd(ROOT/name/'start.json');fin=rd(ROOT/name/('lock.json' if 'model' in name else 'done.json'));assert all(dig(ROOT/k)==h for k,h in st.get('files',{}).items());timeline.extend((st['utc'],fin['utc']))
 assert all(a<=b for a,b in zip(timeline,timeline[1:]))
 meta=dict(utc=time.time(),roots=[len(q) for q in roots],v445_v446_roots_checked=len(before),overlap=0,matched_dose=sum(dd,Counter()),train=[sum((q[1] for q in g),Counter()) for g in (tr[:8],tr[8:])],blind=sum((q[1] for q in bl),Counter()),selected_condition_real_contrast=[sum((q[2][k] for q in bl),Counter()) for k in (0,1)],first_examples=[q[3] for q in bl if q[3]],first_stored_audit={'exit':1,'reason':'shard variable overwritten by integer observation code on final count','preserved':'audit-console.log','repeat':'stored reread only; no environment execution'},scope='All V447 practice chosen purchases and paid independent applications linked to model arrays. All blind signed maps, controlled-vs-natural shared prefix, earned public observations, final actions/prices and future receipts reread; no rerun, no independent expert or prior full-repo audit.');wr(ROOT/'audit.json',meta);print(enc({k:v for k,v in meta.items() if k not in ('first_examples','scope')}),flush=True)
if __name__=='__main__':main()
