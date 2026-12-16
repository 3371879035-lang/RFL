from dataclasses import asdict
from pathlib import Path
import unittest
import numpy as np
import torch
from program import ConsequenceProgram,ConsequenceMemory,weight_hash,save_model,load_model
import arithmetic

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)
MODES=('outcome_score','task_score','task_profile','task_both')


def prefix(net,mode,terminal_only=False):
    mem=ConsequenceMemory(net,mode)
    for i in range(5):
        x=[(-1.)**i,float(i%2),float(i%3-1),i*.03,-i*.02]
        nxt=[x[0],x[1]+1,x[2],x[3],x[4]]
        p=net(x,[1.,0.],mem,mode)
        mem.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,terminal_only or i%3!=0,p)
    return mem


class Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_01_terminal_has_no_coordinate_reconstruction_penalty(self):
        net=ConsequenceProgram(); mem=prefix(net,'task_both')
        f=torch.tensor([[1.,0.],[1.,0.]])
        nxt=torch.tensor([[1.,1.,0.,0.,0.],[-9.,7.,1.,100.,-100.]])
        atoms=net.task_atoms(f,nxt,torch.ones(2),mem)
        torch.testing.assert_close(atoms[0],atoms[1],atol=0,rtol=0)
        self.assertEqual(int(torch.count_nonzero(atoms[:,2:-1])),0)

    @torch.inference_mode()
    def test_02_actual_target_uses_pre_event_facts(self):
        net=ConsequenceProgram(); mem=ConsequenceMemory(net); x=[0.]*5
        p=net(x,[1.,0.],mem)
        mem.observe('one',x,0,[1.,0.],x,False,p)
        actual=mem.last_scores['actual_task_projection']
        self.assertEqual(actual[2:-1],[0.]*6)
        after=net.task_atoms(torch.tensor([[1.,0.]]),torch.tensor([x]),torch.zeros(1),mem)
        self.assertGreater(float(after[0,2]),0)
        self.assertEqual(mem.last_scores['task']['forecast_memory_size'],0)
        torch.testing.assert_close(mem.profiles[0],p['profile'][0],atol=0,rtol=0)

    @torch.inference_mode()
    def test_03_reference_probe_changes_with_observed_feedback(self):
        net=ConsequenceProgram(); mem=ConsequenceMemory(net); x=[0.]*5
        self.assertEqual(int(torch.count_nonzero(net.probe(torch.tensor([x]),mem))),0)
        for i,(a,y) in enumerate(((0,[1.,0.]),(1,[0.,1.]))):
            p=net(x,[1.,0.],mem); mem.observe(str(i),x,a,y,x,True,p)
        actual=net.probe(torch.tensor([x]),mem).reshape(3,2)
        self.assertGreater(float(actual[0,0]),0); self.assertEqual(float(actual[0,1]),0)
        self.assertGreater(float(actual[1,1]),0); self.assertEqual(float(actual[1,0]),0)
        self.assertEqual(int(torch.count_nonzero(actual[2])),0)

    @torch.inference_mode()
    def test_04_projection_read_and_successor_q_against_numpy(self):
        net=ConsequenceProgram(); config=asdict(net.config)
        ad=dict(time_constants=net.time_constants,error_time_constant=net.error_time_constant,eta=net.eta)
        for mode in MODES:
            mem=prefix(net,mode); x=torch.tensor([[1.,0.,0.,.1,.1]])
            queries=torch.cat((x,mem.live_next)); errors=dict(joint=mem.errors.numpy(),task=mem.task_errors.numpy(),outcome=mem.outcome_errors.numpy())
            expected=arithmetic.read(queries.numpy(),mem.rows,errors,mem.profiles.numpy(),mode,config,ad)
            p=net(x[0],[1.,0.],mem,mode)
            np.testing.assert_allclose(p['task_atoms'].numpy(),expected['task_atoms'],atol=2e-6)
            actual=net.read_task(net.distances(queries,mem.source),mem.action,mem,p['task_atoms'],mode)
            for i,k in enumerate(('pooled','allocation','losses','counts','kernels','denominator')):
                np.testing.assert_allclose(actual[i].numpy(),expected[k],atol=3e-6,rtol=3e-5)
            np.testing.assert_allclose(p['profile'].numpy(),expected['profiles'][0],atol=3e-6)
            reward=mem.feedback.numpy()[:,0]; value=reward.copy(); live=mem.live_indices.numpy()
            for _ in range(3):
                nxt=reward.copy(); nxt[live]=reward[live]+.95*(expected['pooled'][1:]@value).max(-1); value=nxt
            np.testing.assert_allclose(p['q'].numpy(),expected['pooled'][0]@value,atol=3e-6)

    @torch.inference_mode()
    def test_05_all_terminal_task_score_equals_outcome_score(self):
        net=ConsequenceProgram(); mem=prefix(net,'task_score',terminal_only=True)
        torch.testing.assert_close(mem.task_errors,mem.outcome_errors,atol=3e-7,rtol=3e-6)
        p=net([1.,0.,0.,0.,0.],[1.,0.],mem,'task_score')
        q=net([1.,0.,0.,0.,0.],[1.,0.],mem,'outcome_score')
        torch.testing.assert_close(p['probabilities'],q['probabilities'],atol=3e-6,rtol=3e-5)

    @torch.inference_mode()
    def test_06_written_weights_fixed_and_round_trip(self):
        net=ConsequenceProgram(); before=weight_hash(net); prefix(net,'task_both')
        self.assertEqual(before,weight_hash(net)); self.assertFalse(any(p.requires_grad for p in net.parameters()))
        self.assertEqual(sum(p.numel() for p in net.parameters()),1191)
        save_model(net,HERE/'unit1/program.pt'); loaded=load_model(HERE/'unit1/program.pt')
        self.assertEqual(before,weight_hash(loaded))


if __name__=='__main__': unittest.main(verbosity=2)
