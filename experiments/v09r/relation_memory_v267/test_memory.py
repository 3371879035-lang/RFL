import unittest
from memory import Ledger,infer_cycle
from revision import strategy,learn_receipts

A=strategy([11],True);B=strategy([],True)
def e(i,c,a,x,req):
    other=B if a==A else A
    plans=(a,(a[0],False),other,(other[0],False))
    return dict(id=i,cycle=c,policy="p"+str(c),current=a,atoms=[x]+[0]*154,
          grid=[dict(cell=k,strategy=p,run=dict(req=r)) for k,(p,r) in enumerate(zip(plans,req))])
def freshness(r):return learn_receipts(r,"current",A,r["cycle"])

class T(unittest.TestCase):
    def test_opposite_direction_uses_same_real_cells_at_original_context(self):
        o=e("before",0,A,8,[[False,True],[False,True],[True,True],[True,True]])
        new=e("after",1,B,1,[[False,True],[False,True],[True,True],[True,True]])
        l=Ledger();l.deposit(o);l.deposit(new)
        fresh=freshness(new);found=l.older_pairs(fresh,1)
        row=next(r for r in found if r["to"]==A)
        self.assertEqual(row["delta"],[-1,0])
        self.assertEqual(row["recorded_cells"],[2,0])
        self.assertEqual(row["atoms"][0],8)
        self.assertEqual(row["cycle"],0)
        self.assertEqual(row["source_policy"],"p0")
    def test_no_extra_vote_with_missing_or_already_direct_pair(self):
        o=e("before",0,A,8,[[False,True],[False,True],[True,True],[True,True]])
        l=Ledger();l.deposit(o)
        f=freshness(o)
        self.assertEqual(l.older_pairs(f,1),[])
        q=dict(f[0],**{"from":B,"to":(([4]),True)},y=2)
        self.assertEqual(l.older_pairs([q],1),[])
    def test_real_opposite_evidence_can_restrict_without_prohibiting_restoration(self):
        o=e("before",0,A,8,[[False,True],[False,True],[True,True],[False,True]])
        new=e("after",1,B,1,[[False,True],[False,True],[True,True],[False,True]])
        l=Ledger();l.deposit(o);l.deposit(new)
        fresh=freshness(new)
        p,m=infer_cycle(l,freshness(o)+fresh,fresh,1,"relations")
        self.assertEqual(m["forward"]["to"],A)
        self.assertIsNone(m["forward"]["test"])
        self.assertTrue(m["changed"])
        self.assertEqual(p["to"],A)
        self.assertIsNotNone(p["test"])
    def test_no_current_repair_does_not_relearn_from_history_alone(self):
        o=e("before",0,A,8,[[False,True],[False,True],[True,True],[False,True]])
        l=Ledger();l.deposit(o)
        self.assertIsNone(infer_cycle(l,freshness(o),[],1,"relations")[0])
if __name__=="__main__":unittest.main(verbosity=2)
