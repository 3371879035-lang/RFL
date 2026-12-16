import unittest
import evidence as E

def t(n,pick=None,catch=False):
    return [[0,i,0,int(i==pick),0,i==n-1 and catch,False] for i in range(n)]

class Test(unittest.TestCase):
    def test_short_success_not_faked_endpoint(self):
        w=dict(at=80,ctx=[4],script=[0,8],already=False,A=t(48,1),Q=t(47,2,True))
        self.assertEqual(E.observed_local(w),(0,0))
        self.assertEqual(E.evidence_delta(w,20),(None,0))
        self.assertEqual(E.evidence_delta(w,47),(None,0))
        self.assertEqual(E.evidence_delta(w,48),(-1,0))
    def test_prior_pick_cannot_be_revoked(self):
        w=dict(at=0,ctx=[12],script=[8],already=True,A=t(10,catch=True),Q=t(128))
        self.assertEqual(E.evidence_delta(w,20),(None,0))
        self.assertEqual(E.evidence_delta(w,128),(1,0))
        self.assertFalse(E.compile_keys({0:w},{0:20},"learned"))
        self.assertEqual(E.compile_keys({0:w},{0:128},"learned"),{(12,)})
    def test_prediction_cannot_itself_grant_written_support(self):
        a=dict(id="prior",age=48,at=80,ctx=[4],script=[0,8],already=True,A=t(48),Q=t(47,catch=True))
        model=E.History([a]);r=model.ask(a,20,28,2)
        self.assertEqual(r.refs,("prior",))
        self.assertEqual(r.focus,0)
        self.assertFalse(E.compile_keys({0:a},{0:20},"learned"))
    def test_real_continuation_without_reexecuting_prefix(self):
        import lab260 as L
        if L.F.BANK is None:L.F.BANK=L.F.W.P.W.MapBank(L.F.W.P.MAPS)
        A,_=L.load_parent(0);x=L.F.fresh(26081111,"train",0)
        r=L.Runner(x,A);f=r.frame();p=L.Pair(r,A,0,L.F.M.key(A.rep,f),(0,11))
        split,pay=p.continuation(5,10);q=p.fork()
        a,b=q.continuation(7,14)
        fresh=L.Pair(r,A,0,L.F.M.key(A.rep,f),(0,11))
        x2,y2=fresh.continuation(12,24)
        self.assertEqual(pay+b,y2)
        self.assertEqual(q.view(),fresh.view())
        self.assertFalse(r.trace)
if __name__=="__main__":unittest.main(verbosity=2)
