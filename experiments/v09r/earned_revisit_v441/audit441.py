"""Reconstruct actions, paid public evidence, complete confirmations, and outcomes. Never executes an episode."""
from field441 import *
from readback437 import receipt,check_path,next_tag
def near(a,b):np.testing.assert_allclose(a,b,rtol=8.e-9,atol=1.e-9)
def recon(q,iq,raw,t,L,b):
 assert raw['t']==t
 if iq<4:
  pp=raw['path'];obs,n=check_path(pp,LIMIT,iq,q['r']);f=fproc([obs[k] for k in range(min(n,LIMIT))],pp['did']);return L.codec.token(b,f,iq),n
 a,v=PAIRS[iq-4];cr=raw['ctrl'];assert set(cr)==set(map(str,(a,v)));_,__,bill=receipt(raw,q['r'],q['g']);rf=raw['ref']['bit'];effective=lambda cc:effect(cc['bit'],rf,q['g']);u=effective(cr[str(v)])-effective(cr[str(a)]);ft=fromctrl(cr[str(v)]);return L.codec.token(b,ft,v)*5+u+2,bill((a,v))
def audit(i):
 L=Library();cfg=rd(W/'fit'/'lock.json');o=W/'field';path=o/f'raw_{i}.jsonl.gz';m0=rd(o/f'exit_{i}.json');assert dig(path)==m0['sha'];rows=[];checks=0;equalprefix=0;changed_later=0;anychanged=0
 with gzip.open(path,'rb') as stream:
  it=iter(map(json.loads,stream));tag=lambda k:next_tag(k,it)
  for typ,q in it:
   assert typ=='case' and not(q['original']['bit']&q['g'])
   for a,b,rf in q['ties']:assert effect(a,rf,q['g'])==effect(b,rf,q['g'])
   x=e.packx(q['original'],q['r'],q['g'],q['ties']);near(x,q['x']);task=L.task(x);base=task[3];fresh=Expert(task,cfg['k']);old=fresh;ck=0;ls=[]
   for it0 in range(7):
    v=single(old).nominate(0,0,False) if it0==6 else None;fq=fullq(0,v) if v is not None else SOURCE[it0];assert tag('history_issue')==[2+it0,fq,v];ob,c,raw=tag('history_receipt');assert recon(q,fq,raw,it0+2,L,base)==(ob,c);old=old.updated(fq,ob);ck+=c;ls.append([fq,ob,c])
   inc=v if single(old).gain(0,v)>0 else 0;ip=tag('prior_locked');assert ip[:2]==[inc,ck];near(ip[2],old.m[COMMON]);near(ip[3],fresh.m[COMMON]);near(ip[4],old.m[4:]@VAL);near(ip[5],fresh.m[4:]@VAL)
   row=dict(root=q['root'],src=[i,q['k'],q['w'],q['h']],inc=inc,cH=ck,source=ls,own_fore=ip[4],new_fore=ip[5],streams=[]);oldp=old.m[COMMON];newp=fresh.m[COMMON];rho=cfg['rho']
   for branch in (0,1):
    assert tag('return')==branch;reps=[]
    for t in (12,18):
     assert tag('common_issue')==[t,COMMON];cz,cp,raw=tag('common_receipt');assert recon(q,COMMON,raw,t,L,base)==(cz,cp)
     sig=(raw['ref']['bit'],raw['ref']['steps'],raw['ctrl']['0']['bit'],len(raw['ctrl']['0']['sub']),raw['ctrl']['3']['bit'],len(raw['ctrl']['3']['sub']))
     rec=tag('choose');quant={};sx={};res={}
     for nm in METHODS:
      h0=mode(old,fresh,rho,nm);h=h0.read(COMMON,cz);sx[nm]=h
      if nm=='fixed_same':quant[nm]=quant['active'];continue
      if nm in ('ordinary','whole_again'):qq=allowed(nm);quant[nm]=min(qq,key=lambda x:(-res['active'][x]['value'],res['active'][x]['cost'],x))
      else:quant[nm],res[nm]=h.choose(inc,cp,allowed(nm))
     assert quant==rec['q'];near(sx['active'].rho,rec['rho'])
     for j,s in res['active'].items():near([s['value'],s['cost']],rec['values'][str(j)])
     aa=quant['active'];qq=sx['active']
     if aa>=0:
      fc=rec['forecast'];near(fc['old'],qq.e[0].m[aa]);near(fc['fresh'],qq.e[1].m[aa]);near(fc['mix'],qq.forecast(aa));assert fc['by_reading']==res['active'][aa]['nom']
     else:assert rec['forecast'] is None
     mk=cz%5;po=oldp[mk::5].sum();pn=newp[mk::5].sum();rt=rho*po/(rho*po+(1-rho)*pn);arms={}
     for nm in METHODS:
      h=sx[nm];a=quant[nm];assert tag('test_issue')==[nm,a];z,c,raw,pr=tag('test_receipt')
      if a<0:assert (z,c,raw,pr)==(None,0,None,None)
      else:
       assert recon(q,a,raw,t+1,L,base)==(z,c);p=h.observation(a,z);near([p['old_p'],p['fresh_p'],p['tv']],[pr['old_p'],pr['fresh_p'],pr['tv']]);h=h.read(a,z)
      nom=h.nominate(inc,cp+c);f=fullq(inc,nom);pre=h.gain(inc,nom);ii,fi,fg,gp=tag('nominate');assert (ii,fi)==(nom,f);near([pre,h.rho],[fg,gp]);y,pf,raw,prf=tag('confirm');assert recon(q,f,raw,t+2,L,base)==(y,pf);zfinal=h.read(f,y);g=zfinal.gain(inc,nom);a1=nom if g>0 else inc;lock=tag('final')
      assert [lock[x] for x in ('v','a','q','rawz','y','cf','cp','extra','total','if_hide_final')]==[nom,a1,a,z,y,pf,cp,c,cp+c+pf,nom if pre>0 else inc]
      near([rho,sx[nm].rho,h.rho,zfinal.rho,pre,g],[lock[x] for x in ('original_rho','after_common','before_final','after_final','before_gain','after_gain')]);assert lock['total']<=128;arms[nm]=lock;checks+=1
     reps.append(dict(cz=cz,sig=sig,cp=cp,rs=sx['active'].rho,rt=float(rt),old_p=float(oldp[cz]),fresh_p=float(newp[cz]),old_terminal=float(po),fresh_terminal=float(pn),q=quant['active'],forecast_opt=rec['values'][str(quant['active'])][0]-rec['values']['-1'][0],arms=arms))
    assert tag('done_return')==branch;row['streams'].append(reps)
   actual=[];finger=[];later=[];bits=[]
   for branch in (0,1):
    Y=[];prefixes=[];paths=[];bt=[]
    for t in range(40,88):
     side,raw=tag('held');assert side==branch and raw['t']==t and set(raw['ctrl'])=={'0','1','2','3'};receipt(raw,q['r'],q['g']);rf=raw['ref']['bit'];cr=[raw['ctrl'][str(v)] for v in range(4)]
     Y.append([effect(z['bit'],rf,q['g']) for z in cr]);bt.append([rf,*[z['bit'] for z in cr]])
     prefixes.append([hashlib.blake2s(enc(z['tr'][:5]).encode(),digest_size=12).hexdigest() for z in cr]);paths.append([hashlib.blake2s(enc(z['tr']).encode(),digest_size=12).hexdigest() for z in cr])
    actual.append(Y);finger.append(prefixes);later.append(paths);bits.append(bt)
   assert finger[0]==finger[1];equalprefix+=48*4;div=int((np.array(later[0])!=np.array(later[1])).sum());changed_later+=div;anychanged+=int(div>0);row['different_paths']=div;row['different_terminal_bits']=int((np.array(bits[0])!=np.array(bits[1])).sum());row['future']=actual
   assert tag('end')==q['root'];rows.append(row)
 assert len(rows)==m0['n'];f=o/f'read_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=2) as fp:fp.write(enc(rows))
 return dict(i=i,n=len(rows),equal_first_five_frames=equalprefix,different_whole_paths=changed_later,at_least_one_physical_difference=anychanged,real_final_decisions=checks,roots=sorted(set(r['root'] for r in rows)),sha=dig(f))
def main():
 o=W/'field';assert rd(o/'done.json')['cases']
 with ProcessPoolExecutor(8) as pp:parts=list(pp.map(audit,range(8)))
 new=set.union(*(set(a.pop('roots')) for a in parts));hist=set()
 for i in range(8):
  with np.load(W/'practice'/f'data_{i}.npz') as f:hist.update(f['root'].tolist())
 assert not hist.intersection(new)
 z=dict(utc=time.time(),cases=sum(a['n'] for a in parts),roots=len(new),practice_roots=len(hist),overlap=0,real_final_decisions=sum(a['real_final_decisions'] for a in parts),equal_first_five_frames=sum(a['equal_first_five_frames'] for a in parts),different_whole_paths=sum(a['different_whole_paths'] for a in parts),at_least_one_physical_difference=sum(a['at_least_one_physical_difference'] for a in parts),shards=parts,source=dig(Path(__file__)));wr(o/'read.json',z);print(enc({k:v for k,v in z.items() if k!='shards'}),flush=True)
if __name__=='__main__':main()

