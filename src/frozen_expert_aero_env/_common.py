"""Shared action adapter, retaining the archived complete-action contract."""
import gymnasium as gym
import numpy as np
from ._loader import load_original

DOMAINS = ("aero",)
VARIANTS = ("pure", "pn_residual")
BANDS = ("train", "test")

def validate(domain, variant, band):
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if band not in BANDS:
        raise ValueError(f"band must be one of {BANDS}")

class CompleteActionEnv(gym.Wrapper):
    """Pure is direct; residual composes the original PN exactly once."""
    def __init__(self, env, domain, variant):
        super().__init__(env)
        self.domain = domain
        self.variant = variant

    def step(self, action):
        # Original Pure path forwards directly to the original Gym environment.
        if self.variant == "pure":
            return self.env.step(action)
        full, detail = self.decode_residual(action)
        pn = load_original("pn")
        obs, reward, terminated, truncated, info = self.env.step(full)
        info = dict(info)
        info["pn_residual_l2"] = float(np.dot(detail["residual_raw"], detail["residual_raw"]))
        info["pn_saturated"] = bool(np.any(np.abs(detail["pn_raw"]) > pn.PN_CONFIG[self.domain]["pn_clip_ratio"] * detail["limits"] + 1e-6))
        info["command_saturated"] = bool(np.any(np.abs(detail["command_before_limits"]) > detail["limits"] + 1e-6))
        return obs, reward, terminated, truncated, info

    def decode_residual(self, action):
        """Return the same complete normalized command used by step()."""
        core = self.env.unwrapped.core
        pn = load_original("pn")
        detail = pn.command(core, action, self.domain)
        params = core.p
        structural = np.array(
            [params.a_max_ey, params.a_max_ez] if self.domain == "3d"
            else [params.a_struct_ey, params.a_struct_ez], dtype=float
        )
        full = np.clip(detail["command_before_limits"] / structural, -1.0, 1.0).astype(np.float32)
        return full, detail
