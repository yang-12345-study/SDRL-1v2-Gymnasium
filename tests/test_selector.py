import importlib
from pathlib import Path
import sys
import numpy as np
import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paper_ppo import Episode, Policy, settings


@pytest.mark.parametrize('domain,n', [('3d',28), ('aero',38)])
def test_window(domain,n):
    api = importlib.import_module('frozen_expert_'+domain+'_env')
    torch.set_num_threads(1)
    torch.manual_seed(2)
    experts = [Policy(domain, k).eval().requires_grad_(False) for k in ('pure','pn_residual')]
    snapshots = [{k:v.clone() for k,v in p.state_dict().items()} for p in experts]
    env = api.make_training_env(domain, 'pure', scenario_seed=51)
    reference = api.make_training_env(domain, 'pn_residual', scenario_seed=51)
    env.unwrapped.max_episode_steps = reference.unwrapped.max_episode_steps = 7
    ep = Episode(env, experts)
    try:
        x = ep.reset(21)
        obs = reference.reset(seed=21)[0]
        assert x.shape == (n+6,)
        np.testing.assert_array_equal(x[:n], obs)
        np.testing.assert_array_equal(x[n:n+2], experts[0].predict(obs))
        np.testing.assert_array_equal(x[n+2:n+4], reference.decode_residual(experts[1].predict(obs))[0])
        np.testing.assert_array_equal(x[-2:], x[n+2:n+4]-x[n:n+2])
        for length, terminal in [(5,False),(2,True)]:
            total,done,used = ep.advance(1,5)
            assert done == terminal and used == length
            expected = []
            for _ in range(length):
                obs,r,_,_,_ = reference.step(experts[1].predict(obs))
                expected.append(r)
            assert total == pytest.approx(sum(expected))
            np.testing.assert_array_equal(ep.features()[:n],obs)
        for policy, old in zip(experts,snapshots):
            for k,v in policy.state_dict().items():
                assert torch.equal(v,old[k])
        assert settings(domain,'sdrl_nn')['switch_penalty'] == 0
        assert 'environment_steps' not in settings(domain, 'standalone_pure')
    finally:
        env.close()
        reference.close()
