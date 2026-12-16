from unittest import TestCase, main

from run_prospective import Actor, Experience, forecast
from prospective import current_probability, fit_current, prepare

A, B = ((), True), ((5,), True)


class Base:
    id = "test incumbent"
    def at(self, point):
        return A
    def state(self):
        return dict(id=self.id)


def recorded(k, c, t, x=(0,), ab=(A,B)):
    return dict(id=str(k), programs=ab, x=x, req=(c,t))


class BeforeDeparture(TestCase):
    def test_unknown_incumbent_is_not_set_to_last_diagnostic_result(self):
        q = [recorded(1,(False,True),(True,True))]
        r = prepare(dict(a=A,b=B,gate=None,support=["1"]),[],q)
        law = forecast(r,(0,))
        self.assertEqual(law["incumbent"],[.25]*4)
        self.assertAlmostEqual(sum(law["relative"]),1.)
        self.assertGreater(law["relative"][0],0.)
        self.assertGreater(law["relative"][2],0.)

    def test_ordinary_successes_change_action_without_future_observations(self):
        q = [recorded(i,(False,True),(True,True)) for i in range(24)]
        q += [recorded(35+i,(True,True),(False,True)) for i in range(8)]
        clause = dict(a=A,b=B,gate=None,support=["0"])
        selected = prepare(clause,[((0,),2)]*24+[((0,),3)]*8,q)
        natural = prepare(clause,[((0,),2)]*3+[((0,),3)]*70,q)
        acting = Actor(Base(),[natural])
        self.assertEqual(Actor(Base(),[selected]).at(dict(atoms=(0,))),B)
        self.assertEqual(acting.at(dict(atoms=(0,))),A)
        self.assertEqual(acting.at(dict(atoms=(0,), future_truth=(False,False))),A)
        self.assertGreater(forecast(natural,(0,))["incumbent"][3],.9)
        self.assertEqual(natural["response"],selected["response"])

    def test_observed_context_can_move_a_marginal_both_ways(self):
        a = fit_current([((2,),3)]*20 + [((9,),2)]*20,(0,10))
        self.assertGreater(current_probability(a,(2,))[3],.8)
        self.assertGreater(current_probability(a,(9,))[2],.8)

    def test_ordinary_updates_only_real_current_programme(self):
        memory = Experience()
        memory.observe(dict(atoms=(2,)),dict(chosen=[[],True],req=[True,True]))
        memory.observe(None,dict(chosen=None,req=[False,False]))
        self.assertEqual(memory.samples(None,A,True),[((2,),3)])
        self.assertFalse(memory.samples(None,B,True))
        self.assertFalse(memory.samples(None,A,True,True))

    def test_pair_reverse_is_physical_transpose_not_synthetic_label(self):
        r = [recorded(1,(False,True),(True,True))]
        rr = [recorded(1,(True,True),(False,True),ab=(B,A))]
        c = dict(a=A,b=B,gate=None,support=["1"])
        self.assertEqual(prepare(c,[((0,),2)],r),prepare(c,[((0,),2)],rr))


if __name__=="__main__":
    main()
