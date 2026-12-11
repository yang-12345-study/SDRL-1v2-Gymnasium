"""Compare identical transitions with and without a terminal event."""
import importlib
import numpy as np
import pytest


@pytest.mark.parametrize('domain', ['3d', 'aero'])
@pytest.mark.parametrize('variant', ['pure', 'pn_residual'])
@pytest.mark.parametrize('outcome', ['goal', 'timeout', 'oob'])
def test_terminal_is_additive(domain, variant, outcome):
    api = importlib.import_module('frozen_expert_'+domain+'_env')
    a,b = [api.make_training_env(domain, variant, scenario_seed=71) for _ in range(2)]
    try:
        np.testing.assert_array_equal(a.reset(seed=72)[0], b.reset(seed=72)[0])
        base = b.unwrapped
        if outcome == 'goal':
            base.set_goal_r(1.e6)
        elif outcome == 'timeout':
            base.max_episode_steps = 1
        else:
            base.params.bound_r = 1.
        action = np.array([0.12, -0.32], dtype=np.float32)
        obs, r, t, tr, _ = a.step(action)
        obs2, r2, t2, tr2, info = b.step(action)
        assert not (t or tr) and (t2 or tr2)
        assert info['done_'+outcome]
        np.testing.assert_array_equal(obs, obs2)
        expected = {'goal':1000+1500*(1-1/2000), 'timeout':-500-400*info['d_goal']/10000, 'oob':-220}
        assert r2-r == pytest.approx(expected[outcome], abs=1.e-6)
    finally:
        a.close()
        b.close()
