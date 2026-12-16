"""Canonical scope sums: equal conditions must not gain weight from float32 order."""
import torch
from program import CombinationProgram as InitialProgram,CombinationMemory,Config,previous,weight_hash,save_model


class CombinationProgram(InitialProgram):
    def distances(self,queries,sources):
        # Observations remain float32. Sum their coordinate differences in float64
        # before equivalence classification; do not add an arbitrary equality tolerance.
        delta=(queries.double()[:,None]-sources.double()[None]).abs()
        return self.scope_distance.weight[0,0].double()*torch.einsum('qnd,sd->sqn',delta,self.masks.double())

    def candidate_distributions(self,distances,identity,memory,mode):
        # Kernel/credit/network computation remains float32. Multiplicities use
        # the canonical distances, not these rounded kernel inputs.
        return super().candidate_distributions(distances.float(),identity,memory,mode)


def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    net=CombinationProgram(Config(**d['config']),d['time_constants'],d['error_time_constant'],d['eta'],d['shared_strength'],d['reference_index'])
    net.load_state_dict(d['state_dict']);return net
