"""Resolve the packaged domain source files using local relative paths."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys

FROZEN = Path(__file__).resolve().parent / "_frozen"

@lru_cache(maxsize=None)
def load_original(name):
    relative = {
        "scenario": "source/sns_base_env.py",
        "pn": "pn_control.py",
        "audit": "audit_utils.py",
    }[name]
    qualified = "frozen_expert_aero_env_original_" + name
    spec = importlib.util.spec_from_file_location(qualified, FROZEN / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    if name == "scenario":
        module.SRC = str(FROZEN / "source/env")
    return module
