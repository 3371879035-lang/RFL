from collections import Counter
import unittest
import pattern as M

def event(i,f,l,x=13):
    return dict(id=i,obs=dict(x=x,atoms=[f]+[0]*9,go=[0,8]),label=l)

class Checks(unittest.TestCase):
    def test_contrast_not_cause_weight(self):
        left=dict(req=[True,False]);right=dict(req=[False,True])
        self.assertEqual(M.delta(left,right),[-1,1])
        self.assertEqual(M.label(M.delta(left,right)),0)
    def test_regroup_observed_collisions_only(self):
        z=[event(0,2,0),event(1,4,2,7)]
        self.assertFalse(M.proposals(z,())[0])
        z.append(event(2,8,2))
        opt,n=M.proposals(z,())
        self.assertEqual(n,1);self.assertEqual(opt[(0,-1,10)],[0,2])
        self.assertGreater(len(opt),0)
        self.assertFalse(M.proposals(z,((0,-1,10),))[0])
    def test_predictive_veto_can_override_fitted_representation(self):
        z=[event(i,2 if i<8 else 8,0 if i<8 else 2) for i in range(16)]
        cases={i:event(i,2 if i%2 else 8,2 if i%2 else 0) for i in range(20,36)}
        got,retro,history=M.phase(z,list(cases),{k:r["obs"] for k,r in cases.items()},
                                   lambda i:cases[i].copy(),list(cases))
        self.assertFalse(history[0]["adopted"])
        self.assertTrue(history[0]["retro_after"])
        self.assertEqual(len(history[0]["outcomes"]),8)
    def test_real_short_fork_and_whole_runtime(self):
        import pursuit as W
        p=W.P;bank=p.W.MapBank(p.MAPS)
        e=p.W.World(bank,25850555,"train",0);o=e.observe()
        f=W.public_view(o,[o.hero],-1)
        d={"obs":f};tw=W.run_pair(0,{0:(e,o,[o.hero],-1,d)})
        self.assertEqual(e.t,0)
        self.assertEqual([tw[s]["trace"][0][0] for s in ("p","q")],f["go"])
        a=W.fit([tw],())
        view=W.play(e,4,a)
        self.assertEqual(e.t,0)
        self.assertEqual(view["actor"],a.identity)
        self.assertEqual(view["decisions"][0]["obs"],f)
        self.assertEqual(view["trace"][0][0],f["go"][view["decisions"][0]["side"]])
if __name__=="__main__":unittest.main(verbosity=2)
