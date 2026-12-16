from pathlib import Path
import json
from actor417 import ProbeNet
from planner417 import query,settled
from adapter417 import make_public
from reader417b import Reader,embed,before,choose
B=Path(__file__).resolve().parent;x=json.loads((B/'evidence.json').read_text(encoding='utf8'));cd=make_public(x['ordinary_trace'],x['public_record']);net=ProbeNet(B/'probe.npz');head=Reader(B/'head.npz');ask=query(*net.distributions(cd['root'],cd['px']),cd['menu']);assert (ask['probe'],ask['channel'])==tuple(x['issued'])
e=x['diagnostic'];j=ask['route'][e['event'][ask['channel']]];assert j==x['nominated'];bb,md=before(embed(net,cd['root'],cd['px']),cd['stats'],cd['inc'],cd['menu'].index(ask['probe']),ask,e['event'],e['y'][1],j)
hidden=head.value(bb,md);kh=choose(hidden,j,cd['inc']);y=x['confirmation'];seen=head.value(bb,md,y['y'][1]);kr=choose(seen,j,cd['inc']);ke=settled(cd,ask,e,j,y);ret={k:cd['targets'][a] if a>=0 else -1 for k,a in [('empirical',ke),('hidden',kh),('read',kr)]};assert ret==x['committed']
print('real stored root; issued sensor / diagnostic / whole confirmation:',ask['channel'],e['event'][ask['channel']],y['y'][:3],'; values when masked:',hidden.tolist(),'; after measurement:',seen.tolist(),'; locked:',ret)

