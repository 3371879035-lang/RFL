"""Optional simulator-free adapter from a target observation and three actual practice receipts.
No guessed result, future field, stored judge score, task fault or task ID is a neural feature.
"""
from card416 import initial,rec
from scheduler416 import serial
def make_card(uid,birth,ctx,encoded_candidates,clauses,programs,base_record):
 r=base_record;f=r['f'];B,st=initial(ctx,encoded_candidates,r);pair=[f['pre'],f['other']]
 return serial(dict(uid=uid,birth=birth,features=B,stats=st,pair=pair,bside=pair.index(r['b']),rules=[[clauses[ix] for ix in programs[j]] for j in pair],paid=[dict(whole=j,y=rec(r[s],j)) for s,j in zip(('one','two','three'),(r['q'],r['a'],r['b']))],forecast={n:f[n] for n in ('mass','gap','pre','other','information')}))

