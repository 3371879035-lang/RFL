"""Stage sources copied and specialized only in the v471 directory; never run with writes elsewhere."""
from pathlib import Path
D=Path(__file__).resolve().parent
old=D.parent/'spatial_receipt_rfl_v470'
for fn in ['world','brain','spatial','fit','voi','loop','dev','run','audit']:
 s=(old/(fn+'470.py')).read_text(encoding='utf-8').replace('470','471')
 for b in [2210,2220,2230,2240,2250,2260,2270,2280,2281,2282,2290,2291]:s=s.replace(str(b),str(b+100))
 if fn=='world':
  s='from region471 import route\n'+s
  s=s.replace('if exitdir>=0 and','if 0<=exitdir<16 and').replace('elif localchanged and localhit<0:localhit=t','''else:
   other=None
   if exitdir>=16:other,origin=route(o,head,xy,path,origin,(X,Y),exitdir-16,reach,a,tags,dist)
   if other is not None and other!=a:
    if routehit<0:routehit=t
    a=other;heldsteps+=1
   elif localchanged and localhit<0:localhit=t''')
 if fn=='run':
  s=s.replace("lock('pretrain.json'","lock('lock.json'").replace("verify('pretrain.json')","verify('lock.json')").replace("lock('lock.json',['pretrain.json'","lock('models_lock.json',['lock.json'").replace("verify('lock.json');verify('lock.json')","verify('lock.json');verify('models_lock.json')").replace("['lock.json','mech_commit.json'","['models_lock.json','mech_commit.json'")
 (D/(fn+'471.py')).write_text(s,encoding='utf-8')

