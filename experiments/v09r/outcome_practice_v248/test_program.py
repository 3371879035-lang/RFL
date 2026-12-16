from pathlib import Path
import unittest
import numpy as np
import torch
from program import OutcomeValueNet,OutcomeMemory,ThreeWayRouter,ThreeWayMemory,weight_hash,save_net,load_net
import arithmetic as ar

HERE=Path(__file__).resolve().parent

def event(i,source,action,feedback,terminal):
    return dict(id=str(i),source=list(source),action=action,feedback=feedback,next=list(source),terminal=terminal)

class OutcomeTests(unittest.TestCase):
    def test_01_only_completed_real_feedback_enters_returns(self):
        net=OutcomeValueNet();m=OutcomeMemory(net);x=[1.,0.,0.,0.,0.]
        self.assertEqual(net(x,[1,0],m)['alpha'].tolist(),[1.,1.,1.])
        self.assertIsNone(m.observe(event('a',x,1,[0,0],False)))
        self.assertEqual(net(x,[1,0],m)['rows'],0)
        rec=m.observe(event('b',[1.,1.,0.,0.,0.],2,[1,0],True))
        np.testing.assert_allclose(rec['returns'],[[.95,0],[1,0]],atol=1e-7)
        self.assertEqual(rec['event_ids'],['a','b']);self.assertEqual(len(m.episodes),1)
        self.assertEqual(len(m.pending),0)

    def test_02_episode_mass_is_not_repeated_evidence(self):
        net=OutcomeValueNet();m=OutcomeMemory(net);x=[0.,0.,0.,0.,0.]
        m.observe(event('a',x,0,[0,0],False));m.observe(event('b',x,0,[1,0],True))
        p=net(x,[1,0],m)
        np.testing.assert_allclose(p['evidence_mass'],[1,0,0])
        np.testing.assert_allclose(p['alpha'],[1.975,1,1],atol=1e-7)
        np.testing.assert_allclose(p['beta'],[1.025,1,1],atol=1e-7)
        # A different goal reads the original factual outcome, not a stored answer.
        q=net(x,[0,1],m)
        np.testing.assert_allclose(q['alpha'],[1,1,1]);np.testing.assert_allclose(q['beta'],[2,1,1])

    def test_03_independent_math_and_three_real_procedures(self):
        net=OutcomeValueNet();m=OutcomeMemory(net)
        for i,(x,a,y) in enumerate([([1.,0.,0.,.1,.2],0,1),([-1.,0.,0.,.2,.1],1,0),([1.,1.,0.,.1,.2],2,1)]):
            m.observe(event(i,x,a,[y,1-y],True))
        x=np.array([1,0,0,.15,.2],np.float32);p=net(x,[1,0],m)
        aa,bb,mm=ar.value_posterior(x,[1,0],m.episodes)
        np.testing.assert_allclose(p['alpha'],aa,atol=3e-7);np.testing.assert_allclose(p['beta'],bb,atol=3e-7)
        np.testing.assert_allclose(p['evidence_mass'],mm,atol=3e-7)
        router=ThreeWayRouter();trials=ThreeWayMemory(router);z=torch.tensor([.1,.2,.7,1.,0.])
        self.assertEqual(router(z,trials)['alpha'].tolist(),[1,1,1])
        trials.observe('real_trial',z,2,1.)
        self.assertEqual(router(z,trials)['alpha'].tolist(),[1,1,2])
        self.assertEqual(router(z,trials)['beta'].tolist(),[1,1,1])

    def test_04_frozen_written_weights_and_reload(self):
        net=OutcomeValueNet();m=OutcomeMemory(net);before=weight_hash(net)
        self.assertEqual(sum(p.numel() for p in net.parameters()),126)
        self.assertEqual(sum(p.numel() for p in ThreeWayRouter().parameters()),120)
        self.assertTrue(all(not p.requires_grad for p in net.parameters()))
        m.observe(event('actual',[0.,0.,0.,0.,0.],0,[1,0],True));net([0]*5,[1,0],m)
        self.assertEqual(before,weight_hash(net))
        save_net(net,HERE/'unit1/outcome_net.pt')
        self.assertEqual(before,weight_hash(load_net(HERE/'unit1/outcome_net.pt')))

if __name__=='__main__':
    torch.set_num_threads(1);unittest.main(verbosity=2)
