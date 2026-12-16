from pathlib import Path
d=Path(__file__).resolve().parent;p=d/'audit471.py';s=p.read_text(encoding='utf-8').split('def result():')[0]
s += '''
def dev_rebuild(tag):
 rows=read(tag+'_panel.json');w=read(tag+'_wire.json');assert len(w)==4 and all(x['native_frames'] and x['sealed_null'] and x['spatial_aligned'] for x in w)
 off=rows[0]['root']-2330*10**12;roots(rows,2330,len(rows),off);ca=read(tag+'_forecast.json');raw=read(tag+'_forecastfit.json');roots(raw,2331,len(raw),off)
 Y=np.array([a['ys'] for a in raw]);assert np.allclose(ca['freq'],(1+Y.sum((0,1)))/(2+4*len(raw)))
 co=np.array(ca['coef']);L=np.array([z['pre']['logit'] for z in raw])
 for j in range(3):
  def loss(a):
   f=a[0]+a[1]*L[:,j];return np.mean(np.logaddexp(0,f)-f*Y[:,:,j].mean(1))+.0005*(a[0]**2+(a[1]-1)**2)
  opt=minimize(loss,[0.,1.],bounds=[(-15,15),(0,5)]);assert abs(loss(co[j])-opt.fun)<1.e-8
 c=Counter();err=np.zeros(3);freq=err.copy()
 for row in rows:
  f=row['f'];assert f['key']==dig([f['v'],f['pre']]);y=np.array(row['ys']);pr=1/(1+np.exp(-np.clip(co[:,0]+co[:,1]*f['pre']['logit'],-25,25)));err+=((y-pr)**2).mean(0);freq+=((y-ca['freq'])**2).mean(0)
  anyhit=eligible=False
  for i,ls in enumerate(row['rows']):
   assert bool(ls)==bool(repair(*f['pairs'][i]))
   if not ls:continue
   eligible=True;c['receipts']+=1;by=Counter()
   for z in ls:
    hd={tuple(q):k for q,k in z['hits']};c['den']+=1;c['repro']+=int(z['rep']);c['any']+=bool(hd);by.update(hd.keys())
    for k,b in f['rows'][i].items():
     assert b['key']==f['key'] and b['charged']==f['rows'][i]['sealed']['charged'];v=hd.get(tuple(b['q']),0);assert v==z['arms'][k];c[k]+=bool(v)
    anyhit|=bool(z['arms']['full'])
   c['fixed']+=max(by.values(),default=0)
  c['eligible_roots']+=eligible;c['hit_roots']+=anyhit
 err/=len(rows);freq/=len(rows);r=read(tag+'_panelstat.json');assert dict(c)==r['counts'] and np.allclose(err,r['brier']) and np.allclose(freq,r['freq_brier'])
 ok=bool(c['eligible_roots']>=8 and c['hit_roots']>=2 and c['fixed']>=.2*c['repro'] and c['fixed']>=.1*c['den'] and c['full']>max(c['sealed'],c['shuffle']) and (err<freq).all());assert ok==r['mechanism_go']
 out=dict(panel=r,passed=False)
 if (D/(tag+'_gatecheck.json')).exists():
  fit=read(tag+'_gatefit.json');cal=read(tag+'_gatecal.json');hold=read(tag+'_gatecheck.json');off=fit[0]['root']-2380*10**12;roots(hold,2382,len(hold),off)
  g=verify_gate(tag,2380,off,len(fit),len(cal));c=check_voi(hold,g)[0];d=[]
  for row in hold:
   v=row['arms'][0];a,b,e=[sum(q[1] for q in h) for h in v['ledger']];go=gatepred(g[0],v['x1'])>0;two=v['can2'] and gatepred(g[0],v['x2'])>0;d.append(a-(e if two else b) if go else 0)
  l=np.mean(d)-t.ppf(.95,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d));good=bool(l>0 and c['gated_fail']<=c['always_fail'] and 0<c['first_buy']<len(d));saved=read(tag+'_gatestat.json');assert good==saved['passed'] and np.isclose(l,saved['stop_lower95'])
  out.update(voi=saved,passed=ok and good)
 return out
def result():
 panels={p.name.split('_panelstat')[0]:dev_rebuild(p.name.split('_panelstat')[0]) for p in sorted(D.glob('*_panelstat.json'))}
 a=read('split.json');z=a['rows'];tapes=[t for b in z for t in b['ts']]
 assert a['stat']['any']==sum(bool(t['hits']) for t in tapes) and a['stat']['fixed']==sum(max(Counter(tuple(q) for t in b['ts'] for q,k in t['hits']).values(),default=0) for b in z)
 out=dict(discovery=a['stat'],development=panels,status='DEVELOPMENT_ONLY')
 if (D/'finish.json').exists():
  locks=[check(n) for n in ('lock.json','models_lock.json','seal.json','open.json','finish.json')];ts=[l['ns'] for l in locks];fit=read('final_fit.json')
  assert panels[locks[0]['tag']]['passed'] and ts[0]<fit['start_ns']<fit['end_ns']<ts[1]<ts[2]<ts[3]<ts[4] and fit['seconds']>=900 and fit['mid']>=450
  for k in ('mech','speed'):assert (D/f'{k}_commit.json').stat().st_mtime_ns<=ts[2]+1000000 and (D/f'{k}_grades.json').stat().st_mtime_ns>=ts[3]-1000000
  out.update(status='FORMAL_COMPLETE',formal_fit=fit,timestamps_ns=ts,mechanism=mechanism(),learning=learning())
 out['hashes']={p.name:sha(p.name) for p in sorted(D.iterdir()) if p.is_file() and p.suffix in ('.py','.md','.json','.pt') and p.name not in ('README.md','RESULTS.json')}
 return out
if __name__=='__main__':
 r=result()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as o:json.dump(r,o,ensure_ascii=False,indent=2,allow_nan=False)
 if (D/'RESULTS.json').exists():assert r==read('RESULTS.json')
 print('VERIFIED',r['status'])
'''
p.write_text(s,encoding='utf-8')
p=d/'run471.py';s=p.read_text(encoding='utf-8');a=s.index(' d=evaluate_dev');b=s.index(' legacy=set()',a)
s=s[:a]+""" from audit471 import dev_rebuild
 return dev_rebuild(tag)['passed']
def timed(i,tag):
 assert ready(i,tag)
"""+s[b:]
s=s.replace("CORE+files+sorted(legacy)+maps","sorted(set(CORE+files+sorted(legacy)+maps+[p.name for p in D.iterdir() if p.suffix in ('.py','.md','.json','.pt') and p.name not in ('README.md','RESULTS.json')] ))")
p.write_text(s,encoding='utf-8')

