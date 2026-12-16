from dataclasses import asdict
from pathlib import Path
import unittest
import numpy as np
import torch
from program import SplitProgram,SplitMemory,previous,weight_hash,save_model,load_model
import arithmetic

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def prefix(net,terminal=False):
    mem=SplitMemory(net)
    for i in range(6):
        x=[(-1.)**i,float(i%2),float(i%3-1),i*.03,-i*.02]
        nxt=[x[0],x[1]+1,x[2],x[3],x[4]]
        p=net(x,[1.,0.],mem)
        mem.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,terminal or i%3!=0,p)
    return mem


class Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_01_equal_heads_restore_v238_bellman(self):
        net=SplitProgram(); mem=prefix(net); old=previous.TransferProgram()
        self.assertEqual(weight_hash(net),weight_hash(old))
        x=[1.,0.,0.,.1,.1]
        p=net(x,[1.,0.],mem,'shared_joint'); q=old(x,[1.,0.],mem)
        for key in ('q','probabilities','allocation','loss_state'):
            torch.testing.assert_close(p[key],q[key],atol=3e-6,rtol=3e-5)

    @torch.inference_mode()
    def test_02_terminal_continuation_ignores_terminal_coordinates(self):
        atoms=torch.tensor([[.707,0.,1.,2.,3.,4.,5.,1.],[.707,0.,-7.,9.,8.,20.,5.,1.]])
        outcome,live=SplitMemory.projections(atoms,2)
        torch.testing.assert_close(live[0],live[1],atol=0,rtol=0)
        self.assertEqual(int(torch.count_nonzero(live[:,:-1])),0)

    @torch.inference_mode()
    def test_03_two_heads_and_successor_values_match_numpy(self):
        net=SplitProgram(); mem=prefix(net); x=torch.tensor([[1.,0.,0.,.1,.1]])
        queries=torch.cat((x,mem.live_next)); c=asdict(net.config)
        ad=dict(time_constants=net.time_constants,error_time_constant=net.error_time_constant,eta=net.eta)
        errors=dict(joint=mem.errors.numpy(),outcome=mem.outcome_errors.numpy(),continuation=mem.continuation_errors.numpy())
        for mode in ('split_joint','split_live'):
            expected=arithmetic.read(queries.numpy(),mem.rows,errors,mem.profiles.numpy(),mode,c,ad)
            actual=net.read_split(net.distances(queries,mem.source),mem.action,mem,mode)
            for actuals,key in zip(actual[:3],('pools','allocations','losses')):
                for a,b in zip(actuals,expected[key]): np.testing.assert_allclose(a.numpy(),b,atol=3e-6,rtol=3e-5)
            p=net(x[0],[1.,0.],mem,mode)
            np.testing.assert_allclose(p['q'].numpy(),arithmetic.bellman(expected,mem.rows,[1.,0.],c)[0],atol=3e-6)
            self.assertFalse(torch.allclose(p['allocation'],p['allocation_continuation']))

    @torch.inference_mode()
    def test_04_terminal_bank_value_is_immediate_head_only(self):
        net=SplitProgram(); mem=prefix(net,True); x=[1.,0.,0.,0.,0.]
        p=net(x,[1.,0.],mem,'split_live')
        torch.testing.assert_close(p['q'],p['outcome_mean'][:,0],atol=3e-6,rtol=3e-5)
        self.assertEqual(mem.last_scores['outcome']['forecast_memory_size'],5)

    @torch.inference_mode()
    def test_05_parameters_unchanged_and_round_trip(self):
        net=SplitProgram(); before=weight_hash(net); prefix(net)
        self.assertEqual(before,weight_hash(net)); self.assertEqual(sum(p.numel() for p in net.parameters()),1155)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        save_model(net,HERE/'unit1/program.pt'); self.assertEqual(before,weight_hash(load_model(HERE/'unit1/program.pt')))


if __name__=='__main__': unittest.main(verbosity=2)
