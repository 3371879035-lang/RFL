import gzip,json,pathlib
for folder in pathlib.Path('wire_exam/capture/0').glob('window*'):
 D=json.loads((folder/'records.json').read_text(encoding='utf8'));seen=set();un={};A={}
 for ix,line in enumerate(gzip.open(folder/'chronology.jsonl.gz','rt',encoding='utf8')):
  f=json.loads(line)
  if f[0]=='n':
   _,wi,a=f
   if a[2] in ('ref','episode','edit','whole'):A[(wi,a[3])]=(a,ix)
  elif f[1]=='issue18':un[f[2]]=(f,ix)
  elif f[1]=='observed18':
   t=D['tickets'][f[2]];u=t['u'];r=D['rows'][u];d=t['dep'];p=t['p'];key=(u,d,p);wi=int(u.split(':')[0]);aij=t['no'];issued=un[aij][1]
   if key in seen:continue
   seen.add(key);z=r['tours'][f'{3+d}:{p}'];a,ai=A[wi,z['ids'][0]];b,bi=A[wi,z['ids'][1]]
   ok=a[2]=='episode' and b[2]=='ref' and a[4:6]==b[4:6]==[r['h'],3+d] and a[1]==b[1]=='paid18' and issued<ai<bi<ix
   if not ok:print(folder.name,u,aij,t['group'],t['s'],issued,ai,bi,ix,'actual',a[:7],b[:6],'want',r['h'],3+d);break

