"""Compare rewards at matching states under matching applied physical actions."""
import numpy as np
import pytest
from frozen_expert_aero_env import make_training_env
from frozen_expert_aero_env._loader import load_original


@pytest.mark.parametrize('domain', ['aero'])
@pytest.mark.parametrize('band', ['easy', 'medium', 'hard'])
def test_training_reward_is_shared_across_action_interfaces(domain, band):
    source=load_original('scenario')
    pure_params=source.make_params(domain,'pure')
    residual_params=source.make_params(domain,'residual')
    assert vars(pure_params)==vars(residual_params)
    pure=make_training_env(domain,'pure',band=band,scenario_seed=3107)
    residual=make_training_env(domain,'pn_residual',band=band,scenario_seed=3107)
    rng=np.random.default_rng(971)
    pn=load_original('pn')
    try:
        np.testing.assert_array_equal(pure.reset(seed=706)[0],residual.reset(seed=706)[0])
        for _ in range(96):
            action=rng.uniform(-1,1,2).astype(np.float32)
            core=residual.unwrapped.core
            detail=pn.command(core,action,domain)
            p=core.p
            structural=np.array([p.a_max_ey,p.a_max_ez] if domain=='3d' else [p.a_struct_ey,p.a_struct_ez],dtype=float)
            full=np.clip(detail['command_before_limits']/structural,-1,1).astype(np.float32)
            a=pure.step(full)
            b=residual.step(action)
            np.testing.assert_array_equal(a[0],b[0])
            assert a[1]==b[1]
            assert a[2:4]==b[2:4]
            if a[2] or a[3]:
                np.testing.assert_array_equal(pure.reset()[0],residual.reset()[0])
    finally:
        pure.close()
        residual.close()
