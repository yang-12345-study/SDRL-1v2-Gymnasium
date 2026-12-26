"""Exercise the paper CLI without running PPO."""
import importlib
import json
import sys

import pytest


@pytest.mark.parametrize('domain,expert,selector,total', [('3d', 34, 16, 84), ('aero', 23, 6, 52)])
def test_paper_limits(monkeypatch, tmp_path, domain, expert, selector, total):
    pytest.importorskip('torch')
    import paper_ppo

    calls = {}

    def record(api, root, domain, stage, seed, limit):
        calls[stage] = limit
        (root / f'{stage}.json').write_text(json.dumps({'environment_steps': limit}))

    monkeypatch.setattr(paper_ppo, 'train', record)
    args = ['paper_ppo.py', 'train', '--domain', domain, '--out', str(tmp_path)]
    monkeypatch.setattr(sys, 'argv', args)
    paper_ppo.main()
    expected = dict(pure=expert, pn_residual=expert, sdrl_nn=selector,
                    standalone_pure=total, standalone_pn_residual=total)
    assert calls == {key: n * 1_000_000 for key, n in expected.items()}
    for stage, n in expected.items():
        calls.clear()
        monkeypatch.setattr(sys, 'argv', args + ['--stage', stage])
        paper_ppo.main()
        assert calls == {stage: n * 1_000_000}
    calls.clear()
    monkeypatch.setattr(sys, 'argv', args + ['--limits', '1', '2', '3'])
    with pytest.raises(SystemExit, match='2'):
        paper_ppo.main()
    assert not calls


@pytest.mark.parametrize('domain', ['3d', 'aero'])
def test_paper_step_cost(domain):
    source = importlib.import_module(f'frozen_expert_{domain}_env._loader').load_original('scenario')
    for variant in ('pure', 'residual'):
        assert source.make_params(domain, variant).step_cost == 0.08
