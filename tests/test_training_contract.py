"""Guard equal rewards/configuration and rejection of incompatible expert recipes."""
from pathlib import Path
import json
import numpy as np
import pytest
from sdrl_gym.physics import E,compose
from sdrl_gym.validation import validate_lowlevel_config,validate_gate_config

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('domain',['3d','aero'])
@pytest.mark.parametrize('seed',[0,1,2])
def test_lowlevel_recipes_share_reward_and_paired_learning_settings(domain,seed):
    pure=json.loads((ROOT/f'configs/lowlevel/{domain}_pure_s{seed}.json').read_text())
    residual=json.loads((ROOT/f'configs/lowlevel/{domain}_pn_residual_s{seed}.json').read_text())
    for cfg in [pure,residual]:validate_lowlevel_config(cfg)
    for key in ['reward_variant','ppo','physical_budget','n_envs','worker_seeds','model_seed',
                'reset_seed','noise_seed','development_scenario_seed','development_reset_seed']:
        assert pure[key]==residual[key]
    residual['reward_variant']='residual'
    with pytest.raises(ValueError,match='Pure reward'):validate_lowlevel_config(residual)

@pytest.mark.parametrize('domain',['3d','aero'])
def test_portable_physics_uses_same_parameters_and_reward(domain):
    pure=E.make_env(domain,'pure','medium',seed=100)
    residual=E.make_env(domain,'residual','medium',seed=100)
    try:
        assert vars(pure.unwrapped.core.p)==vars(residual.unwrapped.core.p)
        np.testing.assert_array_equal(pure.reset(seed=900)[0],residual.reset(seed=900)[0])
        rng=np.random.default_rng(2)
        for _ in range(40):
            full,_=compose(residual.unwrapped.core,rng.uniform(-1,1,2),domain)
            a=pure.step(full);b=residual.step(full)
            np.testing.assert_array_equal(a[0],b[0]);assert a[1:4]==b[1:4]
            if a[2] or a[3]:break
    finally:pure.close();residual.close()

def test_formal_sdrl_rejects_smoke_experts(tmp_path):
    cfg=json.loads((ROOT/'configs/sdrl/3d_s0.json').read_text())
    manifest=tmp_path/'experts.json'
    manifest.write_text(json.dumps({'training_reward':'pure','integration_smoke_only':True,
        'domains':{'3d':{role:{'training_reward':'pure'} for role in ['pure','pn_residual']}}}))
    cfg['experts_manifest']=str(manifest)
    with pytest.raises(ValueError,match='Smoke experts'):validate_gate_config(cfg,False)
    validate_gate_config(cfg,True)
