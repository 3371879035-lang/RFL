import unittest
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
import arithmetic as ar
from program import ValueProgram,ValueMemory,previous,weight_hash,save_model,load_model

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)


def prefix(net,mode,count):
    m=ValueMemory(net)
    for i in range(count):
        stage=i%2;x=[float((-1)**(i//2)),float(stage),float(i//2%3-1),.02*i,-.01*i]
        nxt=x.copy();nxt[1]+=1
        f=[float(stage and i//2%2==0),float(stage and i//2%2==1)]
        p=net(x,[1.,0.],m,mode);m.observe(str(i),x,i%3,f,nxt,bool(stage),p)
    return m


def arrays(m):
    return dict(joint=m.errors.numpy(),outcome=m.outcome_errors.numpy(),mean=m.mean_errors.numpy(),value=m.value_errors.numpy(),goals=m.value_goals.numpy())


def reconstruction(net,m,x,nxt,mode):
    queries=[x]+[e['next'] for e in m.rows if not e['terminal']]+[nxt]
    r=ar.read(queries,m.rows,arrays(m),m.profiles.numpy(),mode,asdict(net.config),dict(time_constants=net.time_constants,error_time_constant=12,eta=24),[1.,0.])
    return r,ar.plan(r,m.rows,[1.,0.],asdict(net.config),mode)


class Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_01_target_uses_actual_successor_before_current_event_is_inserted(self):
        net=ValueProgram();m=prefix(net,'goal_bellman',4)
        x=[1.,0.,0.,.03,-.02];nxt=[1.,1.,0.,.03,-.02]
        p=net(x,[1.,0.],m,'goal_bellman');old_error=m.value_errors.clone();old_critic=p['critic_values'].clone()
        r,(_,mean,critic)=reconstruction(net,m,x,nxt,'goal_bellman')
        e=dict(feedback=[1.,0.],terminal=False)
        target,_,continuation=ar.observed_target(r,critic,e,[1.,0.],asdict(net.config),'goal_bellman')
        m.observe('actual-new',x,0,e['feedback'],nxt,False,p)
        self.assertEqual(len(m),5);self.assertEqual(m.last_value_score['target_memory_size'],4)
        self.assertEqual(m.last_value_score['forecast_memory_size'],4)
        self.assertAlmostEqual(m.last_value_score['target'],target,places=5)
        self.assertAlmostEqual(m.last_value_score['continuation'],continuation,places=5)
        np.testing.assert_allclose(m.last_value_score['error'],(mean[:,0]-target)**2,atol=4e-6)
        torch.testing.assert_close(old_error,m.value_errors[:4],atol=0,rtol=0)
        torch.testing.assert_close(old_critic,p['critic_values'],atol=0,rtol=0)

    @torch.inference_mode()
    def test_02_numpy_scope_credit_forecasts_and_full_action_values(self):
        for mode in ('goal_now','goal_bellman'):
            net=ValueProgram();m=prefix(net,mode,7);x=[1.,0.,0.,.11,-.03];nxt=[1.,1.,0.,.11,-.03]
            r,(q,mean,critic)=reconstruction(net,m,x,nxt,mode)
            queries=torch.tensor([x]+[e['next'] for e in m.rows if not e['terminal']]+[nxt])
            values=net.read_value(net.distances(queries,m.source),m.action,m,torch.tensor([1.,0.]))
            for actual,key in zip(values,('pooled','allocation','losses','counts','distribution','profiles')):
                np.testing.assert_allclose(actual.numpy(),r[key],atol=4e-6,rtol=3e-5)
            p=net(x,[1.,0.],m,mode)
            np.testing.assert_allclose(p['q'].numpy(),q,atol=4e-6)
            np.testing.assert_allclose(p['value_mean'].numpy(),mean,atol=4e-6)
            np.testing.assert_allclose(p['critic_values'].numpy(),critic,atol=4e-6)

    @torch.inference_mode()
    def test_03_single_step_equivalence_and_new_goal_credit(self):
        nets=[ValueProgram(),ValueProgram()];memories=[ValueMemory(net) for net in nets]
        for i in range(8):
            x=[float((-1)**i),0.,0.,.01*i,-.02*i];nxt=x.copy();nxt[1]=1.
            goal=[1.,0.] if i<4 else [0.,1.]
            predictions=[net(x,goal,m,mode) for net,m,mode in zip(nets,memories,('goal_now','goal_bellman'))]
            for field in ('q','probabilities','allocation','value_mean'):
                torch.testing.assert_close(predictions[0][field],predictions[1][field],atol=0,rtol=0)
            if i==4:
                torch.testing.assert_close(predictions[0]['loss_state'],torch.zeros_like(predictions[0]['loss_state']))
            for m,p in zip(memories,predictions):
                m.observe(str(i),x,i%3,[float(i%2),float(1-i%2)],nxt,True,p)
                self.assertEqual(m.last_value_score['continuation'],0.)
            torch.testing.assert_close(memories[0].value_errors,memories[1].value_errors,atol=0,rtol=0)

    @torch.inference_mode()
    def test_04_fixed_parameters_and_saved_model(self):
        net=ValueProgram();before=weight_hash(net);prefix(net,'goal_bellman',3)
        self.assertEqual(before,weight_hash(net));self.assertEqual(before,weight_hash(previous.TrajectoryProgram()))
        self.assertEqual(sum(p.numel() for p in net.parameters()),1155)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        save_model(net,HERE/'unit1/program.pt');self.assertEqual(before,weight_hash(load_model(HERE/'unit1/program.pt')))


if __name__=='__main__':unittest.main(verbosity=2)
