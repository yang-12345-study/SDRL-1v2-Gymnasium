# SDRL 1v2 Gymnasium environments

Gymnasium implementations of the two airborne 1v2 reach–avoid environments used in the paper: the
**3D kinematic** environment and the **3D aerodynamic (Aero)** environment. One evader must reach a fixed
goal while two interceptors guided by proportional navigation (PN) try to capture it.

The release includes fixed initial states, two environment implementations and a PPO
implementation based on the published specifications. Model weights are excluded.

## Repository layout

| Path | Content |
|---|---|
| `src/frozen_expert_3d_env/` | 3D kinematic environment: factories, scenario sampler, dynamics, PN, reward, observation |
| `src/frozen_expert_aero_env/` | 3D aerodynamic environment with the same interface |
| `src/*/data/banks/` | Fixed initial-state banks (1,000 cases each) |
| `src/*/_frozen/pn_control.py` | PN command and PN-plus-residual action composition |
| `docs/environment.md` | Scenario ranges, fixed parameters, observation layout, actions, reward and termination |
| `tests/` | Environment parity and reward-consistency tests |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[test,train]"
export OPENBLAS_CORETYPE=Prescott   # x86-64 OpenBLAS, before importing NumPy
python -m pytest -q
python -m frozen_expert_3d_env.verify --all-test-initials
python -m frozen_expert_aero_env.verify --all-test-initials
```

Python 3.10–3.12, NumPy 1.26.0 and Gymnasium 1.2.3.

## Usage

```python
from frozen_expert_3d_env import make_training_env, make_test_env, load_cases

# Train set: a fresh scenario at every reset
env = make_training_env(domain="3d", variant="pure", band="train", scenario_seed=0)
obs, info = env.reset(seed=0)

# Test set: one fixed initial state from the bank
cases = load_cases(domain="3d", band="test")
test_env = make_test_env(domain="3d", variant="pure", band="test", case_id=cases[0]["case_id"])
```

Use `frozen_expert_aero_env` and `domain="aero"` for the aerodynamic environment.

- `variant="pure"`: the action is the complete normalized acceleration command (pitch, yaw).
- `variant="pn_residual"`: the action is a residual added once to the PN command.

## Train set and test set

Use `band="train"` for fresh training resets. The fixed train bank supports paired
in-distribution reporting. Use `band="test"` for final paired evaluation only.
Each domain has 1,000 fixed cases per split. Keep rule fitting and independent
confirmation on the train distribution. The supplied banks do not identify the
historical rule-fitting and confirmation samples.

## PPO experiments

The [stage configuration](configs/paper.json) follows Appendix Table V.
Each training run uses independent environment instances stepped synchronously on
the CPU. The two experts are trained independently. Their parameters and running
observation statistics are frozen before training the selector. The selector sees
the current task observation, the two complete normalized commands and the
residual expert command minus the pure expert command (34 or 44 entries).
The selected expert updates its command at every simulation update. The selector receives the cumulative task reward
within the decision window. Both experts retain process rewards at termination.

Run from the repository root. With no `--limits`, training uses the paper
allocation for the selected domain and stages. To change the split, pass
`--limits PURE RESIDUAL SELECTOR` or one value for a single stage. Each
standalone baseline always receives the full domain total.

```bash
for domain in 3d aero; do
  python paper_ppo.py train --domain "$domain" --seed 0 --out outputs/run01
  python paper_ppo.py evaluate --domain "$domain" --out outputs/run01 --split test --cases 1000
done
```

Use `--stage sdrl` to restrict training or evaluation to the two component
experts and SDRL-NN. Each evaluation file includes case IDs, initial hashes,
episode lengths and outcomes. For in-distribution reporting use `--split train`
in evaluation. Trained policies are saved in separate domain folders. Choose a
fresh output directory for each seed.

### Reproduction details

This implementation uses running observation standardization with clipping at
±10, Adam with epsilon 1e-5, a value loss coefficient of 0.5 and a gradient norm
limit of 0.5. These are implementation choices. Use the pinned NumPy version
and x86-64 OpenBLAS profile above for strict reference checks. Other numerical
backends may produce different bitwise hashes. No reference digest is replaced.
The public banks cover the two endpoint conditions. The original intermediate
factorial case banks, LLM extraction workflow and historical model weights are
outside this release.

Scenario ranges for each band are listed in [docs/environment.md](docs/environment.md).

## Training interaction budgets

Budgets count underlying environment interactions summed over workers, per environment
and training seed. The SDRL total is the sum of Pure RL, Residual RL and SDRL-NN
selector training. Each independently trained Pure RL or Residual RL baseline
receives that full total.

| Environment | Pure RL expert | Residual RL expert | SDRL-NN selector | SDRL total | Each standalone baseline |
|---|---:|---:|---:|---:|---:|
| Gym 3D | 34,000,000 | 34,000,000 | 16,000,000 | 84,000,000 | 84,000,000 |
| Gym Aero | 23,000,000 | 23,000,000 | 6,000,000 | 52,000,000 | 52,000,000 |
| MuJoCo 2D | 4,000,000 | 4,000,000 | 3,000,000 | 11,000,000 | 11,000,000 |
| MuJoCo 3D | 18,000,000 | 18,000,000 | 7,000,000 | 43,000,000 | 43,000,000 |
| MuJoCo Aero | 32,000,000 | 32,000,000 | 8,000,000 | 72,000,000 | 72,000,000 |

The defaults in [configs/training_budgets.json](configs/training_budgets.json)
follow Appendix Table VII. Each row applies to one training seed. Explicit
overrides are custom allocations. For a three-stage run they must sum to
the SDRL total. The counters in run logs record actual environment steps.
These targets do not describe historical checkpoints.

This repository provides training entry points for Gym 3D and Gym Aero.
The MuJoCo entries are shared budget specifications; MuJoCo 3D/Aero training
entry points are not included in the current releases.

## Related repositories

- [SDRL-1v2-MuJoCo](https://github.com/yang-12345-study/SDRL-1v2-MuJoCo): planar MuJoCo task used for the physical-robot experiments
- [SDRL-MuJoCo-RealRobot-Videos](https://github.com/yang-12345-study/SDRL-MuJoCo-RealRobot-Videos): simulation and physical-robot videos
