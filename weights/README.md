# Frozen policy parameters

The policy parameters of the controllers evaluated in the Gymnasium environments. Each setting has the
two frozen experts and the neural selector that chooses between them.

| Directory | Role | Observation | Action | Hidden layers |
|---|---|---:|---|---|
| `gym_3d/expert0` | Pure RL expert, 3D kinematic | 28 | continuous, 2 | 256, 256 |
| `gym_3d/expert1` | Residual RL expert, 3D kinematic | 28 | continuous, 2 | 256, 256 |
| `gym_3d/nn` | SDRL-NN selector, 3D kinematic | 34 | 1 of 2 experts | 256, 256 |
| `gym_aero/expert0` | Pure RL expert, Aero dynamic | 38 | continuous, 2 | 256, 256 |
| `gym_aero/expert1` | Residual RL expert, Aero dynamic | 38 | continuous, 2 | 256, 256 |
| `gym_aero/nn` | SDRL-NN selector, Aero dynamic | 44 | 1 of 2 experts | 256, 256 |
| `baselines/aero_pure_24M` | single-policy Pure RL control, 24,002,560 steps | 38 | continuous, 2 | 459, 459 |
| `baselines/aero_residual_24M` | single-policy Residual RL control, 24,018,944 steps | 38 | continuous, 2 | 459, 459 |

The selector observation is the expert observation plus the meta features the selector sees: 28 + 6 in
the kinematic environment and 38 + 6 in the aerodynamic one.

The MuJoCo Aero setting of the [MuJoCo repository](https://github.com/yang-12345-study/SDRL-1v2-MuJoCo)
runs these same `gym_aero` parameters inside MuJoCo, which is why that repository does not publish a
separate Aero set.

## Files in each directory

| File | What it is |
|---|---|
| `weights.npz` | the layer weights and biases as plain arrays, plus the observation normalization statistics |
| `model.json` | layer sizes, activations, action type, whether observations are normalized, the SHA-256 of the training artifact the export came from, and the SHA-256 of `weights.npz` |
| `original_model.zip`, `original_cps_nn.zip` | the training checkpoint as saved by the training run |
| `original_normalizer.pkl`, `original_cps_nn_vecnormalize.pkl` | the observation normalizer as saved by the training run |
| `normalizer.json` | the same normalization statistics in plain text |
| `actor.npz`, `actor.json` | the same export under its earlier file names, kept so older loaders keep working |
| `manifest.json` | for the baselines: the interaction count and training band of the checkpoint |

`weights.npz` plus `model.json` are enough to run a policy from numpy alone: apply the normalization,
then the dense layers with the listed activations. The `.zip` and `.pkl` files are the untouched training
artifacts for anyone who prefers to load them with the original training library.

The selectors are discrete: output 0 selects `expert0`, output 1 selects `expert1`. A selection is made
once every five physical steps. Published checkpoint settings, train/test roles, archived sampler
supports and step counts are listed in [`docs/paper_checkpoints.json`](../docs/paper_checkpoints.json) and the repository README;
the current shared-reward PPO settings are in [`docs/paper_parameters.md`](../docs/paper_parameters.md)
and the training configurations under `configs/`.

