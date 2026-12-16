"""Extend the same prospective field instrumentation for the paid parent/revision and matched rich/sparse readers."""
from pathlib import Path
o=Path(__file__).resolve().parent;s=(o/'practice448.py').read_text('utf8')
def rep(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b)
rep("from policy447 import Predictor as Previous","from policy447 import Predictor as Previous\nfrom rich448 import Receiver\nfrom amend448 import Amendment")
rep("'legacy447','legacy_sign')","'legacy447','legacy_sign','rich_self','sparse_self','rich_ordinary','parent_account','proposed_account','adopted_account')")
rep(" labs=('self',) if active else ARMS",""" assert ph in ('active_b','field');base_net=ns.get('basis') if not active else Planner(BASIS);amend=Amendment();adopt=rd(ROOT/'adoption.json')['adopted'] if not active else False
 if not active:readers={'rich':Receiver('rich',net),'sparse':Receiver('sparse',net)}
 labs=('self','parent_account','proposed_account') if active else ARMS""")
rep("for arm in labs:\n     if arm.startswith","for arm in labs:\n     if arm in ('parent_account','proposed_account','adopted_account'):\n      if 'parentH' not in polset:polset['parentH']=base_net.context(X,F) if active else ctx['basis']\n      dd=records[0]['d'];q,c=dd['q'],dd['c'];d=dict(q=q,c=c,pi=1.,top=dd['top'],cert=base_net.sign(polset['parentH'],q,c));\n      if arm!='parent_account':d['new_account']=amend.sign(base_net,polset['parentH'],q,c,hold)\n     elif arm=='rich_ordinary':d={**records[1]['d']}\n     elif arm.startswith")
rep("('terminal','masked','misbound'):d=", "('terminal','masked','misbound','rich_self','sparse_self'):d=")
rep("HH=ctx.get(arm,H)\n     if q>=0","HH=ctx.get(arm,H)\n     if arm in ('parent_account','proposed_account','adopted_account'):HH=polset['parentH'];nn=base_net\n     if q>=0")
rep("wp,nom=nn.update(HH,q,c,s,route)","wp,nom=nn.update(HH,q,c,s,route)\n      if arm in ('rich_self','sparse_self','rich_ordinary'):wp,nom=readers['sparse' if arm=='sparse_self' else 'rich'].use(HH,X,q,c,s,memo[q][0],wp)")
rep("pred=nn.reserve(HH,wp,hold);mov=", """pred=nn.reserve(HH,wp,hold);rec['rev_on']=False
     if arm in ('proposed_account','adopted_account'):
      on,pa,na=amend.update(nn,HH,q,c,s,wp,hold);rec['rev_on']=on
      if arm=='proposed_account' or adopt:pred,nom=pa,na
     mov=""")
rep("wp,pred]);assert s<0", "wp,pred,rec['rev_on']]);assert s<0")
rep("top=w['d']['top'],nom=w['nom']", "top=w['d']['top'],rev_nom=[z['nom'] for z in records[1:]],rev_fin=[z['fin'] for z in records[1:]],rev_whole=[z['whole'] for z in records[1:]],rev_pred=[z['pred'] for z in records[1:]],rev_on=records[2]['rev_on'],nom=w['nom']")
rep("rival=H['rival'],rival_actions=", "rev_on=records[labs.index('proposed_account')]['rev_on'],rival=H['rival'],rival_actions=")
rep("nm+'/lock.json']+([BASIS+'/lock.json',OLD+'/lock.json']","nm+'/lock.json','practice_extended448.py','amend448.py','amendment/lock.json','REVISION.md','rich448.py','READER.md']+(['adoption.json','readers/lock.json',BASIS+'/lock.json',OLD+'/lock.json']")
with (o/'practice_extended448.py').open('x',encoding='utf8',newline='\n') as f:f.write(s)

