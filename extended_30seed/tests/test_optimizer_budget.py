"""Synthetic objective test for the seven optimizer proposal budgets."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dmsxai.config import OPTIMIZERS, SearchConfig
from dmsxai.optimizers import run_optimizer

class Objective:
    def __init__(self):
        self.n_calls = self.n_trained = 0
    def __call__(self, mask):
        self.n_calls += 1
        k = np.count_nonzero(mask)
        return 0.0 if k < 6 else 1.0 - 0.01 * k

if __name__ == '__main__':
    cfg = SearchConfig(n_particles=25, max_iter=40)
    for name in OPTIMIZERS:
        result = run_optimizer(name, Objective(), 41, 42, cfg)
        assert result.n_calls == cfg.budget == 1000
        assert len(result.history) == cfg.max_iter
        assert result.best_mask.sum() >= 6
        assert np.all(np.diff(result.history) >= -1e-12)
        print(name, result.n_calls, 'OK')
    print('OPTIMIZER_BUDGET_CHECK_OK')
