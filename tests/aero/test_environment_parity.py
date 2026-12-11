"""Real trajectories against the archived action/physics implementation."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pytest
from frozen_expert_aero_env import make_training_env, make_test_env, load_cases
from frozen_expert_aero_env._loader import FROZEN, load_original
from frozen_expert_aero_env.verify import verify_sources

@pytest.fixture(scope="module")
def reference():
    # Unchanged archived module resolves its original sibling imports here.
    sys.path.insert(0, str(FROZEN))
    try:
        spec = importlib.util.spec_from_file_location("parity_archived_external_env", FROZEN / "external_env.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(FROZEN))

def test_original_source_hashes():
    assert verify_sources() == {"status": "PASS", "original_files": 9}

@pytest.mark.parametrize("domain", ["aero"])
@pytest.mark.parametrize("variant", ["pure", "pn_residual"])
@pytest.mark.parametrize("band", ["train"])
def test_training_real_steps_match_unchanged_reference(reference, domain, variant, band):
    new = make_training_env(domain, variant, band=band, scenario_seed=12345)
    old = reference.E.make_env(domain, "pure" if variant == "pure" else "residual", band, seed=12345)
    actions = np.random.default_rng(678).uniform(-1, 1, (48, 2)).astype(np.float32)
    try:
        a, _ = new.reset(seed=9876)
        b, _ = old.reset(seed=9876)
        np.testing.assert_array_equal(a, b)
        assert a.shape == ((28,) if domain == "3d" else (38,))
        for action in actions:
            full = reference.compose(old.unwrapped.core, action, domain)[0] if variant == "pn_residual" else action
            actual = new.step(action)
            expected = old.step(full)
            np.testing.assert_array_equal(actual[0], expected[0])
            assert actual[1:4] == expected[1:4]
            np.testing.assert_array_equal(new.unwrapped.core.prev_a_cmd, old.unwrapped.core.prev_a_cmd)
            if actual[2] or actual[3]:
                break
        # Subsequent training resets must retain the original advancing stream.
        np.testing.assert_array_equal(new.reset(seed=9876)[0], old.reset(seed=9876)[0])
    finally:
        new.close()
        old.close()

@pytest.mark.parametrize("domain", ["aero"])
@pytest.mark.parametrize("variant", ["pure", "pn_residual"])
def test_fixed_case_uses_common_reward_and_exact_seed_pair(reference, domain, variant):
    case = load_cases(domain, "test")[654]
    env = make_test_env(domain, variant, case_id=654, strict_initial=False)
    old = reference.E.make_env(domain, "pure", "test", seed=case["scenario_seed"])
    action = np.array([0.25, -0.5], dtype=np.float32)
    try:
        obs, info = env.reset()
        np.testing.assert_array_equal(obs, old.reset(seed=case["reset_seed"])[0])
        assert info["test_reward_variant"] == "pure"
        for _ in range(32):
            full = reference.compose(old.unwrapped.core, action, domain)[0] if variant == "pn_residual" else action
            a, b = env.step(action), old.step(full)
            np.testing.assert_array_equal(a[0], b[0])
            assert a[1:4] == b[1:4]
            if a[2] or a[3]:
                break
        np.testing.assert_array_equal(obs, env.reset()[0])
        assert info["case"]["reset_seed"] == case["reset_seed"]
        with pytest.raises(ValueError):
            env.reset(seed=123)
    finally:
        env.close()
        old.close()

def test_strict_initial_mismatch_fails_without_replacing_reference():
    env = make_test_env("aero", case_id=0)
    try:
        env.expected_initial = "0" * 64
        with pytest.raises(RuntimeError, match="initial SHA mismatch"):
            env.reset()
    finally:
        env.close()

@pytest.mark.parametrize("domain", ["aero"])
def test_casebanks_and_references_are_complete(domain):
    for band in ("train", "test"):
        cases = load_cases(domain, band)
        assert len(cases) == 1000
        assert [c["case_id"] for c in cases] == list(range(1000))
        assert all(c["band"] == band for c in cases)

def test_reject_unknown_public_inputs():
    with pytest.raises(ValueError):
        make_training_env("wrong-domain")
    with pytest.raises(ValueError):
        make_training_env("aero", variant="residual_typo")
    with pytest.raises(ValueError):
        make_test_env("aero", case_id=1000)


def test_no_training_on_test_split():
    with pytest.raises(ValueError, match="train split"):
        make_training_env(band="test")
