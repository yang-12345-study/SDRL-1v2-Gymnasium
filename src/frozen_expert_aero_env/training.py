"""Training environment: fresh scenario stream, explicit Easy/Medium support."""
from ._common import CompleteActionEnv, validate
from ._loader import load_original

def make_training_env(domain="aero", variant="pure", *, band="medium", scenario_seed=0):
    """Create an unnormalized Gymnasium environment; Medium is explicit default.

    Pure uses the original aggressive reward and direct complete action.
    PN residual uses the same Pure reward and external PN composition.
    Original frozen-expert reproduction explicitly passes band='easy'.
    Each reset advances the scenario RNG; reset(seed=...) seeds base reset only.
    """
    validate(domain, variant, band)
    source = load_original("scenario")
    reward_variant = "pure"
    env = source.make_env(domain, reward_variant, band, seed=int(scenario_seed))
    return CompleteActionEnv(env, domain, variant)
