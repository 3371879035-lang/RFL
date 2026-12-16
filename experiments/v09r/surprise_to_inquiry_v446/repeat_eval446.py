from repeat_field446 import TYPE,MODES
from questions446 import *
from repeat_fit446 import score
from evaluate446 import RootMeans,roots
from audit441 import receipt,recon
def check(i):
 o=BASE/'repeat_field';m=rd(o/f'exit_{i}.json');rp=o/f'raw_{i}.jsonl.gz';dp=o/f'data_{i}.npz';assert dig(rp)==m['raw'] and dig(dp)==m['data'];model=rd(BASE/'repeat_fit'/'lock.json')['model'];lib=Library()
 with np.load(dp) as f:D=dict(f)
 n=-1;ct=Counter()
 with gzip.open(rp,'rb') as fp:
  for line in fp:
   k,v=json.loads(line)
   if k=='case':n+=1;src=v;assert D['rt'][n]==src['root'];base=lib.task(src['x'])[3];boards={};sign={};settled={};apps=[0,0];srcs=[]
   elif k=='source':t,q,z,c,p=v;assert recon(src,q,p,t,lib,base)==(z,c);srcs.append(t)
   elif k=='carry':assert srcs==list(range(2,9))
   elif k=='branch':b=v
   elif k=='trial':
    t,q,z,c,p=v
    if t==38:assert len(sign)==4;ct['physical_repeat_pairs']+=1
    assert recon(src,q,p,t,lib,base)==(z,c)
    # Each branch's second visit starts before either branch consumes repeat information. Infer the branch of later repeat holds from its per-arm seal, not current tag.
    if t!=38:boards[b,t,q]=(z,c,p)
    else:pending=(q,z,c,p)
   elif k=='signed_repeat':
    b0,j,I,F,V,eligible,z,x,sc,flags=v;assert b==b0 and not settled and (b,j) not in sign;assert boards[b,24,fullq(I,V)][0]==z and eligible==(I!=V and VAL[z]==0)
    assert np.isclose(sc,score(model,np.array(x)) if eligible else 0.)
    rnd=eligible and (hh(f'repeat-rng446:{i}:{src["root"]}:{b}')%2**32)/2**32<model['fraction'];buy=eligible and sc>model['threshold'];assert flags==[False,eligible,buy,rnd,buy];sign[b,j]=v
   elif k=='sealed_deploy':
    bb,j,I,F,V,dz,c,out,fee=v;assert len(sign)==4 and sign[bb,j][2:5]==[I,F,V];eligible=sign[bb,j][5];q=fullq(I,V)
    if eligible:
     if (bb,38,q) not in boards:
      qq,zz,cc,p=pending;assert qq==q;boards[bb,38,q]=(zz,cc,p);pending=None
     z,cc,p=boards[bb,38,q];assert c==cc and dz==sg(I,V)*VAL[z]
    else:assert dz==c==0
    choice=V if dz>0 else I if dz<0 else F;fl=sign[bb,j][-1];assert out==[choice if go and jj!=4 else F for jj,go in enumerate(fl)] and fee==[c*int(t) for t in fl];assert out==D['new'][n,bb,j].tolist() and fee==D['fee'][n,bb,j].tolist();settled[bb,j]=out
   elif k=='app':
    b,t,p=v;assert len(settled)==4 and t==400+apps[b] and p['t']==t;apps[b]+=1;receipt(p,src['r'],src['g']);expected={D['before'][n,b,j] for j in (0,1)}|{D['nom'][n,b,j] for j in (0,1)}|{D['initial'][n,b,j] for j in (0,1)};assert set(map(int,p['ctrl']))==expected;ys=D['y'][n,b,t-400];assert set(np.flatnonzero(np.isfinite(ys)))==expected
    for a in expected:assert ys[a]==effect(p['ctrl'][str(a)]['bit'],p['ref']['bit'],src['g'])
    ct['future_tapes']+=1
   elif k=='end':assert src['root']==v and apps==[32,32];ct['cases']+=1
 assert n+1==m['n'];return ct,D
def main():
 with ProcessPoolExecutor(5) as ex:rows=list(ex.map(check,range(8)))
 ct=sum((c for c,_ in rows),Counter());d={k:np.concatenate([v[k] for c,v in rows]) for k in rows[0][1]};newroots=set(d['rt']);past=roots(BASE/'blind')|roots(BASE/'practice_valid')|roots(V445/'practice_b')|roots(V445/'blind')
 for fn in (BASE/'factual').glob('choices_*.jsonl.gz'):
  with gzip.open(fn,'rb') as f:past.update(json.loads(v)['rt'] for v in f)
 assert not newroots&past;S=RootMeans(d['rt']);a=np.arange(len(d['rt']))[:,None];b=np.arange(2)[None,:];Y=d['y'].mean(2);val=lambda v:Y[a,b,v];arr={};flow={}
 for j,arm in enumerate(TYPE):
  I=d['before'][...,j];F=d['initial'][...,j];C=d['C'][...,j];first=val(F);v0=val(I);g=d['eligible'][...,j];flow[arm]={}
  for z,mode in enumerate(MODES):
   R=d['new'][...,j,z];cost=d['fee'][...,j,z];v=val(R);op=cost>0;chg=R!=F;dd=v-first
   arr[arm,mode]=dict(future_per1000=1000*v,added_area128_per1000=1000*(cost*first+(128-cost)*v)/128,common_area256_per1000=1000*(C*v0+cost*first+(256-C-cost)*v)/256,extra_steps=cost,all_visit_steps=C+cost)
   assert np.all(C+cost<=256) and np.isfinite(v).all()
   flow[arm][mode]=dict(eligible=int(g.sum()),bought=int(op.sum()),informative=int((op&(d['delta'][...,j]!=0)).sum()),changed=int(chg.sum()),better_equal_worse_on_changes=[int((chg&m).sum()) for m in (dd>0,dd==0,dd<0)],mean_extra_steps=S.stat(cost))
 cmp={}
 for a1,m1,a0,m0 in [*((a,m,a,'stop') for a in TYPE for m in ('always','learned','random')), *((a,'learned',a,m) for a in TYPE for m in ('always','random','pay_ignore')),*[('inquiry',m,'ordinary',m) for m in ('stop','always','learned')]]:
  cmp['/'.join((a1,m1))+' - '+'/'.join((a0,m0))]={k:S.stat(v-arr[a0,m0][k]) for k,v in arr[a1,m1].items()}
 meta=rd(BASE/'repeat_field'/'done.json');st=rd(BASE/'repeat_field'/'start.json');fit=rd(BASE/'repeat_fit'/'lock.json');assert fit['utc']<st['utc'] and all(dig(BASE/k)==h for k,h in st['files'].items());out=dict(utc=time.time(),fresh_roots=len(newroots),overlap=0,n=len(d['rt']),visits=len(d['rt'])*2,independent_execution_minutes=(meta['utc']-st['utc'])/60,training_fit=fit,scope='Independent new environment roots; 32 future disturbances per variant. Initial ordinary vs offered innovation on same paid episode; optional repeat sign is a fixed instrument, buying head is learned from previous practice-only and tested out of sample. 128 ticks after first full confirmation or 256 from common second-visit origin. Root-paired bootstrap intervals exploratory.',readback=ct,flows=flow,comparisons=cmp);wr(BASE/'repeat_result.json',out);print(enc([len(newroots),ct,flow]))
if __name__=='__main__':main()

