"""Replay only the saved public observations from a real case; NumPy only."""
from pathlib import Path
import json
from actor417 import ProbeNet,posterior
from planner417 import query,settled
from adapter417 import make_public
P=Path(__file__).resolve().parent
x=json.loads((P/'example.json').read_text(encoding='utf8'));cd=make_public(x['trace'],x['before']);n=ProbeNet(P/'probe.npz');q=query(*n.distributions(cd['root'],cd['px']),cd['menu']);assert (q['probe'],q['channel'],q['pre'])==tuple(x['issued'])
print('before acting: issued program',cd['rules'][q['probe']],'sensor',q['channel'],'if-left',q['L'][1],'if-right',q['L'][2])
o=x['diagnostic']['event'][q['channel']];side=q['route'][o];assert side==x['nominated'];print('after actual diagnostic:',o,'posterior',posterior(q,o),'whole confirmation target',cd['rules'][cd['targets'][side]])
ret=settled(cd,q,x['diagnostic'],side,x['ordinary_confirmation']);action=-1 if ret<0 else cd['targets'][ret];assert action==x['locked'];print('after ordinary physical confirmation:',x['ordinary_confirmation']['y'][:3],'locked',action)

