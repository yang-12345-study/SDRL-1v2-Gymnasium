"""Fixed cases: common Pure reward, fixed scenario/reset seeds, strict Hard SHA."""
import json
from pathlib import Path
import gymnasium as gym
from ._common import CompleteActionEnv, validate
from ._loader import load_original

BANKS = Path(__file__).resolve().parent / "data/banks"

def load_cases(domain="aero", band="hard"):
    validate(domain, "pure", band)
    with (BANKS / f"common_{domain}_{band}.json").open(encoding="utf-8") as f:
        return json.load(f)

class FixedCaseEnv(gym.Wrapper):
    def __init__(self, domain, variant, band, case, strict_initial):
        self.domain, self.variant, self.band = domain, variant, band
        self.case = dict(case)
        self.strict_initial = strict_initial
        self.expected_initial = None
        if band == "hard":
            references = json.loads((BANKS / f"{domain}_initial_reference.json").read_text(encoding="utf-8"))
            self.expected_initial = next(r["initial_sha256"] for r in references if r["case_id"] == case["case_id"])
        self._already_reset = False
        super().__init__(self._new_env())

    def _new_env(self):
        source = load_original("scenario")
        # Test reward is common for every method, as in the frozen evaluator.
        base = source.make_env(self.domain, "pure", self.band, seed=self.case["scenario_seed"])
        return CompleteActionEnv(base, self.domain, self.variant)

    def reset(self, *, seed=None, options=None):
        if seed is not None and int(seed) != self.case["reset_seed"]:
            raise ValueError("Fixed-case reset seed cannot replace the casebank seed")
        if options:
            raise ValueError("Fixed-case testing does not accept reset options")
        # Each replay starts with the exact original scenario RNG state.
        if self._already_reset:
            self.env.close()
            self.env = self._new_env()
        obs, info = self.env.reset(seed=self.case["reset_seed"])
        self._already_reset = True
        audit = load_original("audit")
        actual = audit.digest(audit.state(self.env, obs))
        matches = actual == self.expected_initial if self.expected_initial else None
        if self.strict_initial and self.expected_initial and not matches:
            raise RuntimeError(
                f"CommonHard initial SHA mismatch: {self.domain} case {self.case['case_id']}; "
                f"actual={actual}, expected={self.expected_initial}. "
                "Use the documented reference numerical runtime; keep the original case unchanged."
            )
        return obs, {**info, "case": dict(self.case), "initial_sha256": actual,
                     "expected_initial_sha256": self.expected_initial,
                     "initial_sha256_matches": matches, "strict_initial": self.strict_initial,
                     "test_reward_variant": "pure"}

def make_test_env(domain="aero", variant="pure", *, band="hard", case_id=0, strict_initial=True):
    """Recreate one fixed case; Hard initial SHA verification is on by default.

    Easy/Medium historical casebanks have no bundled initial SHA references.
    strict_initial=False is for interface checks, not exact historical parity.
    """
    validate(domain, variant, band)
    cases = load_cases(domain, band)
    case = next((r for r in cases if r["case_id"] == case_id), None)
    if case is None:
        raise ValueError(f"Unknown case_id {case_id} in {domain}/{band}")
    return FixedCaseEnv(domain, variant, band, case, strict_initial)
