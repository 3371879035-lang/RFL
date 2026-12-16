import unittest
from types import SimpleNamespace

from run_308 import Controller,Drive,Trial,recovery_node
from rfl_recurrence import Book,Evidence,arrived,entry_records,loss_after,subset_value


class Basic:
    def action(self,t,x,a):
        return 2


class Table:
    def __init__(self,pick):
        self.pick=pick
        self.inputs=[]

    def best(self,x,a,goals,response):
        self.inputs.append((x,a,goals,response))
        return self.pick,2,.5,(1,)


def observation(t,previous,made,h):
    return SimpleNamespace(at=SimpleNamespace(x=(t,previous)),made=made,heat=h,damaged=False,missed=False)


class Recurrence(unittest.TestCase):
    def test_follow_read_uses_measured_not_imagined_step_feedback(self):
        z=(2,4,3)
        r0=(1,-2,0,0,1,-2,0,0)
        r1=(2,2,0,0,2,2,0,0)
        pairs=[Evidence(i,2,2,b,z,r,v) for i,(b,r,v) in enumerate(
            ((1,r0,1),(1,r1,-1),(3,r0,-1),(3,r1,1)))]
        self.assertEqual(Book(pairs,8,True).best(z,2,2,r0)[0],1)
        self.assertEqual(Book(pairs,8,True).best(z,2,2,r1)[0],3)
        self.assertIsNone(Book(pairs,8,False).best(z,2,2,r0))

    def test_no_double_count_and_root_exclusion(self):
        q=Evidence(9,1,2,0,(2,5,3),(),1)
        b=Book((q,)*6,8,False)
        self.assertEqual(b.estimate(q.state,1,0,2,()),(.5,(9,)))
        self.assertEqual(b.estimate(q.state,1,0,2,(),exclude=9),(0.,()))

    def test_indefinite_response_and_repeat_have_equal_opportunities(self):
        e=Table(1);f=Table(3)
        for mode,second in (("first_only",2),("feedback",3),("repeat",1)):
            p=Drive(Controller(Basic(),Basic(),e,f,mode,"example"))
            s=(observation(0,3,1,2),observation(1,2,2,4))
            self.assertEqual(p.act(0,(0,3,3),2,())[0],1)
            self.assertEqual(p.act(1,(1,2,3),2,s[:1])[0],second)
            self.assertEqual(p.act(2,(2,4,3),2,s)[0],second)
            self.assertEqual(p.act(3,(3,6,1),2,s)[0],2)
        self.assertEqual(f.inputs[-1][-1],(1,-1,0,0,2,2,0,0))

    def test_extension_can_skip_several_real_frames(self):
        p=Drive(Trial(Basic(),Basic(),((0,1),(3,0),(7,3))))
        self.assertEqual([p.act(t,(t,4,3),2,())[0] for t in range(8)],[1,2,2,0,2,2,2,3])

    def test_delay_and_whole_preservation_are_different(self):
        steps=[{"at":{"t":t},"damaged":t==3,"missed":False} for t in range(5)]
        self.assertEqual(loss_after({"trace":steps},2,1),3)
        self.assertIsNone(loss_after({"trace":steps},1,1))
        self.assertIsNone(recovery_node(0,1,(0,2,1,2),((0,1),),{"trace":steps,"result":3},0))
        self.assertEqual(subset_value(1,2),-1)
        self.assertEqual(entry_records(7,(3,4,3),2,1,2,2,1).value,-1)


if __name__=="__main__":
    unittest.main()
