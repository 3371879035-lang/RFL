"""Unchanged old tasks plus an observed nuisance-only shift, not shown to learner."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('v235_unchanged_tasks',
    Path(__file__).resolve().parent.parent/'adaptive_weight_program_v235'/'tasks.py')
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)


class World(previous.World):
    def reset(self,episode):
        observation,goal = super().reset(episode)
        if self.task == 'nuisance_shift' and episode >= 64:
            self.x[3] += 2.
            self.x[4] -= 2.
            observation = self.x.copy()
        return observation,goal
