"""Read actual captures; no new simulator calls. Common reconstruction shared with earlier score readers."""
from infra411 import *
from audit410 import trip
from audit407 import nsteps
def native(dp):
 raw={};marks={};cnt=Counter()
 with gzip.open(dp/'native.jsonl.gz','rb') as f:
  for ix,line in enumerate(f):
   v=json.loads(line);k,stage,t=v[:3]
   if t in ('ref','episode','edit'):
    key=k,v[3];assert key not in raw;raw[key]=v,ix;cnt.update(episodes=1,steps=nsteps(v),refs=int(t=='ref'),conditional_edits=int(t=='edit'))
   elif t in ('issue_B','slate','q411','s411','b411','k411'):
    key=k,v[3],t;assert key not in marks;marks[key]=v,ix
 assert Counter(read(dp/'usage.json')['native'])==cnt;return raw,marks,cnt
def original(k,r,raw,marks):
 h,g=r['h'],r['g'];b,bi=raw[k,r['first'][0]];rf,ri=raw[k,r['first'][1]];assert marks[k,h,'issue_B'][1]<min(bi,ri) and b[4:6]==rf[4:6]==[h,-1] and r['failed']==(not bool(b[8]&g))
 if 'opts' not in r:
  for tag in ('slate','q411','s411','b411','k411'):assert (k,h,tag) not in marks
  return b,{}
 (sl,ts),(q,tq),(s,ta),(a,tb),(l,tl)=[marks[k,h,name] for name in ('slate','q411','s411','b411','k411')]
 assert max(bi,ri)<ts<tq<ta<tb<tl and sl[4]==r['opts'] and len(set(map(tuple,sl[4])))==6 and all(t>=4 and b[10][t]==src and src!=dest for t,src,dest in sl[4])
 first,c0=trip(raw,k,r,r['first_test'],0,tq,ta,'probe');second,c1=trip(raw,k,r,r['second_test'],1,ta,tb,'try_incumbent');third,c2=trip(raw,k,r,r['third'],2,tb,tl,'third_live')
 return b,dict(q=q,s=s,b=a,lock=l,lt=tl,first=first,second=second,third=third,cost=(c0,c1,c2))
def independent_keep(q,u,s,v,b,t):
 results=[(q,u),(s,v),(b,t)];choices=[]
 for a in dict.fromkeys((s,b)):
  vals=[y for j,y in results if j==a];choices.append((sum(vals)/len(vals),a))
 return max([(0,-1)]+choices,key=lambda pair:pair[0])[1]
def verify_practice(args):
 i,out,wire=args;src=P/read(out/'start.json')['history'];base=Stats.load(src/'base.npz');data=Stats();models={k:source(i,k) for k in 'UT'};weights=base.fit();ns=Counter();tc=Counter();seen=set();root=out/'models'/str(i);half=read(root/'half.json')['wave']
 def verify_data(f):
  saved=Stats.load(root/f);assert data.n==saved.n and data.weight==saved.weight
  for k in data.fields:
   for x,y in zip(data.fields[k],saved.fields[k]):np.testing.assert_allclose(x,y,atol=1e-8,rtol=5e-11)
 for wi,dp in enumerate(sorted((out/'capture'/str(i)).glob('*_practice')),1):
  raw,mk,cc=native(dp);tc.update(cc)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    bb,z=original(k,r,raw,mk);h,g,rt=r['h'],r['g'],r['rt'];lo=136141100000 if wire else 131141100000;assert lo<=rt<lo+100000000 and (k,rt) not in seen;seen.add((k,rt));ns.update(ordinary=1,fail=int(r['failed']),eligible=int(bool(z)))
    if not z:continue
    ct=Context(bb[9],g,r['opts'],*models[k]);q=ct.q;assert q==r['q']==z['q'][4] and set(z['first'])=={q};o=z['first'][q];s,c=ct.first(o);assert z['s'][4:]==[s,c]==[r['s'],r['c']] and set(z['second'])=={s};v=z['second'][s]
    case=Question(ct,o,v);ss=case.score(weights,'full');b=case.pick(ss);assert b==r['b']==z['b'][4] and case.promise(b)==z['b'][6];np.testing.assert_allclose(ss,z['b'][5],atol=4e-11,rtol=1e-9)
    u=z['third'][b];assert independent_keep(q,o[1],s,v[1],b,u[1])==r['keep']==z['lock'][4];assert set(z['third'])==set(range(6))
    add,_=trip(raw,k,r,r['extra'],3,z['lt'],10**15,'second_teacher_branch');future=[]
    for t,evnt in enumerate(r['future'],4):
     yy,_=trip(raw,k,r,evnt,t,z['lt'],10**15,'fresh_teaching');future.append([yy[j][1] for j in range(6)])
    Y=np.mean(future,0);pred=np.zeros(6)
    for t in (z['third'],add):
     for j in range(6):
      a=independent_keep(q,o[1],s,v[1],j,t[j][1]);pred[j]+=(Y[a] if a>=0 else 0.)*.5
    y=pred-pred[s];np.testing.assert_allclose(r['credit'],y,atol=0,rtol=0);ns.update(choices_differ=int(np.ptp(y)>1e-12));data.teach(case,y,1.)
  whole=Stats();whole.add(base);whole.add(data);weights=whole.fit()
  if wi==half:verify_data('half.npz')
 verify_data('full.npz');meta=read(root/'exit.json');assert Counter(meta['counts'])==ns and Counter(meta['cost'])==tc
 return dict(i=i,counts=ns,native=tc,half_wave=half)
def main():
 mode,name=sys.argv[1:3];ids=modes(mode);out=P/name;man=read(out/'exit.json');assert man['complete'] and read(out/'start.json')['mode']==mode
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(verify_practice,[(i,out,mode=='wire') for i in ids]))
 # Independently verify each deployed level is the joint ridge fit, not eight copies of the archive.
 f=np.load(out/'freeze.npz',allow_pickle=False)
 for tag in ('history','half','full'):
  z=Stats.load(P/read(out/'start.json')['history']/'base.npz')
  if tag!='history':
   for i in ids:z.add(Stats.load(out/'models'/str(i)/(tag+'.npz')))
  for k,w in z.fit().items():np.testing.assert_allclose(f[tag+'_'+k],w,atol=1e-10,rtol=1e-9)
 f.close();dump(out/'audited.json',dict(sources=rr,freeze=sha(out/'freeze.npz'),new_simulations=0));print([(x['i'],x['counts']['eligible']) for x in rr])
if __name__=='__main__':main()

