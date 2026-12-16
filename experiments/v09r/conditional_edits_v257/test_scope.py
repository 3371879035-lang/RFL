import unittest
from scope import Evidence, BASE, ALWAYS, compare, learn, uses, separators, mixed

def typed(*outcomes):
    return dict(requirements=list(outcomes), raw=list(outcomes))

class TestScope(unittest.TestCase):
    def test_separation_against_exhaustive(self):
        for good, bad in (({0, 1}, {2, 4, 5}), ({9}, {3,6,1,2,11}), (set(), {8}), ({4,6}, {3,7})):
            ok = [s for s in range(16) if all(p&s != n&s for p in good for n in bad)]
            expected = {s for s in ok if not any(t!=s and t&s==t for t in ok)}
            self.assertEqual(set(separators(good,bad)),expected)

    def test_known_good_generalizes_but_contested_is_not_forced_positive(self):
        m=Evidence()
        yes=lambda i,a: typed(bool(a),True)
        no=lambda i,a: typed(True,not bool(a))
        m.add(compare(0,0,(BASE,ALWAYS),yes,"0"))
        m.add(compare(2,2,(BASE,ALWAYS),no,"2"))
        rule,=m.rules("grown",3)
        self.assertEqual(rule.mask,2)
        self.assertEqual([uses(rule.program(),x) for x in range(4)],[1,1,0,0])
        m.add(compare(0,0,(BASE,ALWAYS),no,"later"))
        self.assertEqual(m.sources()["contested"],[0])
        self.assertEqual(m.rules("grown",3)[0].program(),BASE)

    def test_only_actual_different_action_can_teach_effect_and_orientation(self):
        m=Evidence()
        f=lambda i,a:typed(a==1,True)
        m.add(compare(5,3,(BASE,BASE),f,"same"))
        self.assertFalse(m.visits)
        m.add(compare(5,3,(ALWAYS,BASE),f,"withdraw"))
        self.assertEqual(m.sources()["plus"],[(3,"withdraw")])
        self.assertFalse(m.sources()["minus"])

    def test_prospective_action_used_not_original_edit_for_all_cases(self):
        ctx={x:x%4 for x in range(32)}
        f=lambda i,a: typed(bool(a),True) if ctx[i]&2==0 else typed(True,not a)
        warm=[compare(i,ctx[i],(BASE,ALWAYS),f,f"origin/{i}") for i in (0,2)]
        self.assertTrue(mixed(warm))
        p=[dict(query=[.1,.2,.3],choice=.4,priority=list(ctx)) for j in range(3)]
        z=learn("grown",2,ctx,warm,list(range(4,32)),f,p)
        self.assertEqual(z["waves"][0]["decision"],"keep")
        self.assertEqual(z["final"],(2,(0,)))
        for w in z["waves"]:
            for tr in w["whole"]:
                self.assertEqual(tr["sides"],[uses(w["before"],tr["x"]), uses(w["proposed"],tr["x"])])
if __name__ == "__main__":
    unittest.main(verbosity=2)
