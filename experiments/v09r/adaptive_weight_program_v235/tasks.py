"""Reuse unchanged V234 tasks on new worlds; add two targeted change cases."""
import importlib.util
from pathlib import Path
import sys
import numpy as np

OLD = Path(__file__).resolve().parent.parent/'weight_program_core_v234'
sys.path.insert(0, str(OLD))
spec = importlib.util.spec_from_file_location('v234_task_definitions', OLD/'run.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)


class World(old.World):
    def step(self, action):
        if self.task not in ('localized_reversal', 'stochastic_reversal'):
            return super().step(action)
        ci = int(self.context > 0)
        changes = self.task == 'stochastic_reversal' or self.context > 0
        if self.episode >= 64 and changes:
            ci = (ci+1) % 3
        correct = action == self.permutation[ci]
        if self.task == 'stochastic_reversal':
            correct = self.noise[self.episode] < (.8 if correct else .2)
        feedback = np.array([float(correct), float(not correct)], np.float32)
        self.stage += 1
        self.x[1] = float(self.stage)
        return self.x.copy(), feedback, True, float(feedback @ self.goal)
