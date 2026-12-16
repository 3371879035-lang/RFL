import unittest
from route_feedback import ArrivalMemory,conduct


class Route(unittest.TestCase):
    def test_many_subjects_from_one_root_cast_one_vote(self):
        a=ArrivalMemory()
        self.assertEqual(a.predict((),0),(.5,0))
        for _ in range(17):a.observe((),0,("t","same real source"),True)
        self.assertEqual(a.predict((),0),(2/3,1))
        a.observe((),0,("t","other real source"),False)
        self.assertEqual(a.predict((),0),(.5,2))
        self.assertEqual(a.predict((),1),(.5,0))

    def tiny(self,active):
        roots=[(dict(id="r"+str(i),point=False),i) for i in (0,1)]
        actual=[]
        def walk(root,x,a,i):
            actual.append((x,a))
            return dict(id="n"+str(i),point=True),10+x
        def ask(j,offer,paid):
            possible=[(k,q) for k,q in offer if q[0]["point"]]
            if possible:
                k,(r,v)=possible[0]
                return k,dict(test_paid=True)
        z,answers=conduct(roots,lambda x:(x<5),lambda x:[0,1,2],walk,
                          lambda r:r["point"],lambda x:0. if x else 0.,
                          lambda x:(x,),0,ArrivalMemory(),active,4,2,2,ask)
        return z,answers,actual

    def test_paid_answer_can_move_next_action_to_other_root(self):
        static,ordinary,w=self.tiny(False)
        guided,answers,q=self.tiny(True)
        self.assertEqual(static["steps"],guided["steps"])
        self.assertEqual(len(ordinary),len(answers))
        self.assertEqual([a["paid_at_question"] for a in answers],[2,4])
        self.assertEqual(w[0][0],w[1][0])
        self.assertNotEqual(q[0][0],q[1][0])
        self.assertEqual(len(q),4)

    def test_only_real_action_changes_learned_next_direction(self):
        b=ArrivalMemory()
        b.observe(("public",),0,("prior","r0"),False)
        b.observe(("public",),1,("prior","r1"),True)
        def walk(root,x,a,i):
            return dict(id="child",point=False),2
        roots=[(dict(id="r0",point=False),0)]
        z,unused=conduct(roots,lambda x:x,lambda x:[0,1] if x==0 else [],walk,
                          lambda r:r["point"],lambda _:1.,lambda _:("public",),0,b,True,1,1,1,lambda *args:None)
        self.assertEqual(z["edges"][0]["action"],1)
        self.assertEqual(z["edges"][0]["without_arrival_memory"],(0,0))
        self.assertEqual(b.predict(("public",),1),(.5,2))


if __name__=="__main__":unittest.main()
