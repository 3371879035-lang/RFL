import unittest
import compose as M

def out(req,tokens=(0,8),force=2):
    return dict(req=req,tokens=list(tokens),forced=force,trace=[[0,0,0,0,0,False,False] for _ in tokens])

class Test(unittest.TestCase):
    def test_compose_from_independently_used_fragments(self):
        fs=[M.Fragment("u",(4,),(0,8),1),M.Fragment("v",(4,),(2,9),1)]
        q=M.Memory(fs).propose("compose",(4,),1,.2,None)
        by={f.src:f.program for f in fs}
        self.assertEqual(q["kind"],"splice")
        self.assertEqual(q["program"],sum((by[x][a:b] for x,a,b in q["links"]),()))
        self.assertTrue(M.admissible(q["program"]))
        self.assertNotIn(q["program"],{f.program for f in fs})
    def test_no_tail_credit_from_first_action_or_unexecuted(self):
        e=M.Memory([]);base=out([False,False]);q=out([True,False]);ctx=(0,)
        e.receipt("same",ctx,(0,8),base,q,q)
        self.assertFalse(e.policies())
        e.receipt("real",ctx,(0,8),base,q,base)
        self.assertEqual(e.policies()[0]["tail"],["real"])
        e.receipt("actual_harm",ctx,(0,8),q,base,q)
        self.assertFalse(e.policies())
        f=M.Memory([]);f.receipt("terminal",ctx,(0,8),base,out([True,False],(0,),1),base)
        self.assertFalse(f.policies())
    def test_same_program_interpreter_on_a_real_world(self):
        import fieldrun as F
        base,_=F.restore(0)
        F.BANK=F.W.P.W.MapBank(F.W.P.MAPS)
        s=F.fresh(25960000,"train",0)
        frame=F.W.public_view(s[1],s[2],s[3]);k=F.M.key(base.rep,frame)
        prim=(1,9)
        a=F.make_controller(base,[]);p=F.make_controller(base,[dict(ctx=k,program=prim)])
        x,_=F.run(s,a,10,prim);y,_=F.run(s,p,10);h,_=F.run(s,a,10,prim[:1])
        self.assertEqual(s[0].t,0)
        self.assertEqual(x["trace"],y["trace"])
        self.assertEqual(x["trace"][0],h["trace"][0])
        self.assertEqual(y["edits"][0]["plan"],prim)
if __name__=="__main__":unittest.main(verbosity=2)
