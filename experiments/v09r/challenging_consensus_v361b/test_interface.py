"""The integration regression that stopped V361: two live, independent capabilities, no rollouts."""
import io,unittest
from run361b import Study,Scope,torch,prev359,FIRST
from rfl_challenging_consensus_v361 import Prior
class Contract(unittest.TestCase):
    def test_nominal_policy_and_investigator_remain_separate(self):
        scope=Scope(0);scope.load_state_dict(torch.load(prev359.R/'0_scope.pt',weights_only=True,map_location='cpu'))
        investigator=Prior(0);investigator.load_state_dict(torch.load(FIRST/'0_prior.pt',weights_only=True,map_location='cpu'))
        live=Study(0,io.StringIO(),scope,investigator)
        self.assertIs(live.counterexample_prior,investigator)
        self.assertIsNot(live.prior,investigator)
        self.assertTrue(callable(live.prior.ask) and callable(investigator.read))
if __name__=='__main__':unittest.main()
