"""Read native receipts; no environment, retraining, or disclosure of withheld measurement to a policy."""
from world448 import *
from practice_extended448 import ARMS
from concurrent.futures import ProcessPoolExecutor
def ck(a,b):np.testing.assert_allclose(a,b,rtol=3e-5,atol=4.e-7)
def physical(p,q,r):
 if q not in EDGE:return -1
 a,b=P[q];ctr={int(k):x for k,x in p['ctrl'].items()};u,v=ctr[a],ctr[b];axis=0 if (a^b)==1 else 1;t,src,dst=map(int,r[axis]);assert u['sub'][:t]==v['sub'][:t] and u['tr'][:t]==v['tr'][:t];fire=t<len(u['sub']) and u['sub'][t]==src
 if fire:assert v['sub'][t]==dst
 else:assert u['sub']==v['sub'] and u['tr']==v['tr'] and u['bit']==v['bit']
 return int(fire)
def read_job(arg):
 ph,i=arg;o=ROOT/ph;sh=rd(o/('exit_%d.json'%i));path=o/('raw_%d.jsonl.gz'%i);npz=o/('batch_%d.npz'%i);assert dig(path)==sh['raw'] and dig(npz)==sh['data'];N=sh['rows'];count=Counter();rs=set();mode=ph=='discover';active=ph!='field';labs=['self'] if ph=='active_a' else ['self','parent_account','proposed_account'] if ph=='active_b' else list(ARMS)
 with np.load(npz) as z:
  ks=['rt','F','X','Y']+(['Z','C','D'] if mode else ['q','c','s','fee','whole','nom','fin','reserve','check']+(['rev_nom','rev_fin','rev_whole','rev_pred','rev_on'] if ph=='active_b' else []));D={k:z[k] for k in ks}
 n=-1;valid=False
 with gzip.open(path,'rb') as f:
  wanted=(b'["case",',b'["base448",',b'["entry448",',b'["factor448",',b'["application448",',b'["signed448",',b'["purchase448",',b'["nom448",',b'["whole448",',b'["seal448",',b'["reserved448",',b'["end",')
  for line in f:
   if not line.startswith(wanted):continue
   k,u=json.loads(line)
   if k=='case':src=u;rs.add(src['root']);count['cases']+=1;continue
   if k in ('entry448','base448'):
    if valid:assert apps==(24 if active else 48) and (fac==8 if mode else test==4)
    b,v,bill=u;valid=bool(v['g']);apps=0;fac=test=0;signs={};raw={};ws={};noms={};final={};pre={}
    if valid:
     n+=1;assert src['root']==D['rt'][n] and v['F']==D['F'][n];ck(v['X'],D['X'][n]);count['applicable']+=1
    continue
   if k=='end':
    if valid:assert apps==(24 if active else 48) and (fac==8 if mode else test==4)
    valid=False;continue
   assert valid
   if k=='factor448':
    bb,p=u;assert b==bb and p['t']==100+fac and set(map(int,p['ctrl']))==set(range(4));ck(witness(p,src['r'],src['g'],range(6)),D['Z'][n,fac]);ys=effect(p,src['g']);assert [ys[i] for i in range(4)]==D['D'][n,fac].tolist()
    ctr=p['ctrl'];ck([p['ref']['steps']+len(ctr[str(i)]['sub'])+len(ctr[str(j)]['sub']) for i,j in P],D['C'][n,fac]);fac+=1;count['factorial_receipts']+=1
   elif k=='signed448':
    bb,lab,hold,q,_=u;assert bb==b and lab not in signs and not raw and int(D['reserve'][n])==hold
    q0,c=q['q'],q['c'];sg=q['cert'];signs[lab]=q;count['questions_signed']+=1
    if c>=0:
     assert q0!=hold and c in relevant(q0) and sg['query']==[q0,c];ck(np.sum(sg['probabilities'],axis=1),[1,1])
     if sg['rival']:assert sg['actions'][0]!=sg['actions'][1]
    if 'new_account' in q:assert len(q['new_account']['nominee_by_observation'])==18
   elif k=='purchase448':
    bb,q,p=u;assert bb==b and len(signs)==len(labs) and q in {s['q'] for s in signs.values()} and q not in raw and apps==test==0 and len(final)==0 and p['t']==100
    assert set(map(int,p['ctrl']))==set(P[q]);flag=physical(p,q,src['r']);z=witness(p,src['r'],src['g'],[q])[0];raw[q]=(z,costs(p),flag);count['unique_whole_probe_receipts']+=1
   elif k=='nom448':
    bb,lab,s,nom,fee,post,pred,*rev=u;assert b==bb and lab in signs and lab not in noms and not ws and not final;q,c=signs[lab]['q'],signs[lab]['c'];assert fee==(0 if q<0 else raw[q][1]);ck(np.sum(post),1);ck(np.sum(pred,axis=-1),np.ones(J))
    if c>=0:assert raw[q][0][c]==s
    if lab=='self' and q in EDGE:
     zz=raw[q];count['self_one_action']+=1;count['self_actual_requested_action_diverged']+=zz[2];count['self_measured_state_changed_both_alive']+=int(s//3 in (3,5));count['self_one_side_ended']+=int(s//3 in (1,2));count['self_both_absent']+=int(s//3==0)
    if 'new_account' in signs[lab]:
     node=signs[lab]['new_account']
     if lab=='proposed_account':assert rev and bool(rev[0])==node['active_by_observation'][s] and nom==node['nominee_by_observation'][s]
    noms[lab]=(nom,fee,pred);pre[lab]=s
   elif k=='whole448':
    bb,t,x,y,p=u;assert bb==b and len(noms)==len(labs) and not final and set(map(int,p['ctrl']))=={x,y} and p['t']==t;assert (t,x,y) not in ws;ws[t,x,y]=p;count['tested_final_pairs']+=1
   elif k=='seal448':
    bb,lab,nom,fin,fee,price,ds=u;assert bb==b and noms[lab][:2]==(nom,fee) and lab not in final and not test and not apps;F=v['F'];count['final_seals']+=1
    if not lab.startswith('legacy'):
     if nom==F:assert fin==F and price==0 and ds==[]
     else:
      pp=[ws[t,F,nom] for t in (130,131,132)];assert sum(costs(p) for p in pp)==price and [effect(p,src['g'])[nom]-effect(p,src['g'])[F] for p in pp]==ds and fin==(nom if sum(ds)>0 else F)
    else:assert price==costs(ws[130,v['inc'],v['V']])
    final[lab]=fin;at=labs.index(lab)
    if active:
     if lab=='self':assert [D[x][n] for x in ('q','c','s','nom','fin','fee','whole')]==[signs[lab]['q'],signs[lab]['c'],pre[lab],nom,fin,fee,price]
     elif ph=='active_b':assert D['rev_nom'][n,at-1]==nom and D['rev_fin'][n,at-1]==fin and D['rev_whole'][n,at-1]==price;ck(noms[lab][2],D['rev_pred'][n,at-1])
    else:assert [D[x][n,at] for x in ('q','c','s','nom','fin','fee','whole')]==[signs[lab]['q'],signs[lab]['c'],pre[lab],nom,fin,fee,price]
   elif k=='reserved448':
    bb,q,p=u;assert bb==b and q==D['reserve'][n] and p['t']==170+test and len(final)==len(labs) and apps==0;assert set(map(int,p['ctrl']))==set(P[q]);physical(p,q,src['r']);ck(witness(p,src['r'],src['g'],[q])[0],D['check'][n,test]);test+=1;count['independent_interventions']+=1
   elif k=='application448':
    bb,p=u;assert b==bb and (fac==8 if mode else len(final)==len(labs) and test==4) and p['t']==(200 if mode else 270)+apps;ys=effect(p,src['g']);assert set(ys)==set(range(4)) and [ys[i] for i in range(4)]==D['Y'][n,apps].tolist();apps+=1;count['natural_applications']+=1
 assert n+1==N;return rs,count
def main():
 phases=['discover','active_a','active_b','field'];counts={};groups=[]
 with ProcessPoolExecutor(6) as ex:
  for ph in phases:
   v=list(ex.map(read_job,[(ph,i) for i in range(8)]));counts[ph]=sum((x[1] for x in v),Counter());groups.append(set.union(*(x[0] for x in v)));print(ph,counts[ph]['applicable'],flush=True)
 before=set()
 for p in ('practice','trial','long_practice','blind','long_blind'):
  for f in (PREV/p).glob('data_*.npz'):
   with np.load(f) as z:before.update(map(int,z['rt']))
 assert not any(x&y for i,x in enumerate(groups) for y in groups[i+1:]) and not any(x&before for x in groups)
 seq=[]
 for name in ('discover','basis','active_a','round_a','amendment','active_b','round_b','readers','field'):
  o=ROOT/name;s=rd(o/'start.json');f=rd(o/('done.json' if name in phases else 'lock.json'))
  for k,h in {**s.get('files',{}),**s.get('source',{}),**s.get('sources',{})}.items():assert dig(ROOT/k)==h
  seq.extend((s['utc'],f['utc']))
 assert all(a<=b for a,b in zip(seq,seq[1:])) and rd(ROOT/'adoption.json')['utc']<rd(ROOT/'field'/'start.json')['utc'];out=dict(counts=counts,source_roots=[len(x) for x in groups],V447_used_roots=len(before),overlap=0,scope='Full V448 native streams for discovery arrays, all issued purchases and source-coordinate linkage, nomination/whole/held-out chronology and future consequences. Stored evidence only; no repeat environment execution.');wr(ROOT/'audit.json',out);print(enc(counts['field']),flush=True)
if __name__=='__main__':main()

