# Environment specification

Notation: Kin. = 3D kinematic environment, Aero = 3D aerodynamic environment.

Paths below are relative to `src/<env>/_frozen/source/`, where `<env>` is `frozen_expert_3d_env` (Kin.)
or `frozen_expert_aero_env` (Aero). `<model1>` stands for
`env/3d/model1_pursuit_evasion_gym_3d_pure_rl_v2_updated.py` (Kin.) or
`env/3d_aero/model1_pursuit_evasion_gym_3d_pure_rl_aero_h2500_aligned.py` (Aero).

## Scenario ranges

All ranges are sampled uniformly.

| Parameter | Train set (`train`) | Test set (`test`) |
|---|---|---|
| Difficulty factor $`\kappa`$ (Kin.) | 0.86–0.94 | 1.00–1.08 |
| Difficulty factor $`\kappa`$ (Aero) | 1.05–1.15 | 1.22–1.32 |
| Initial heading offset $`\lvert\psi_0\rvert`$ | 10°–45° | 45°–75° |
| Interceptor forward position $`p_x`$ (m) | 3,000–3,800 | 3,800–4,500 |
| Goal forward position $`g_x`$ (m) | 7,500–8,500 | 8,500–9,500 |

| Fixed parameter | Value |
|---|---|
| Evader lateral / vertical offset (m) | [−1500, 1500] |
| Interceptor formation center offset (m) | [−400, 400] |
| Interceptor formation half-span (m) | [800, 1700] |
| Initial evader speed (m/s) | 200 |
| Initial interceptor speed (m/s) | 150 $`\kappa`$ |
| Number of interceptors | 2 |
| Goal / capture radius (m) | 20 / 80 |
| Boundary radius (m) | 12,000 |
| Time step (s) | 0.05 |
| Episode time limit (s) | 100 |
| Interceptor guidance | PN, $`N = 3`$ |

| Where in the code | |
|---|---|
| Band ranges, formation offsets, goal radius | `BANDS`, `sample_scenario`, `make_env` in `sns_base_env.py` |
| Speeds, capture and boundary radius, time step, acceleration limits | parameter dataclass in `<model1>` |
| Interceptor PN | `src/<env>/_frozen/pn_control.py` |
| Fixed initial-state banks | `src/<env>/data/banks/common_<domain>_<band>.json` |

The source file keeps a default goal radius of 300 m; the scenario wrapper sets it to 20 m
(`set_goal_r(20.0)`).

## Termination

An episode ends when the evader:
- reaches the goal radius,
- is captured,
- leaves the boundary radius,
- reaches the time limit.

In Aero, ground contact (altitude < 0) also ends the episode.

## Observation

$`o^{\mathrm{Kin}}_t = o_{\mathrm{base}} \in \mathbb{R}^{28}`$ and
$`o^{\mathrm{Aero}}_t = (o_{\mathrm{base}}, o_{\mathrm{aux}}) \in \mathbb{R}^{38}`$, built in `_update_obs`
of `<model1>`.

For $`j \in \{g, p_1, p_2\}`$ define $`\mathbf r_j = \mathbf p_j - \mathbf p_e`$,
$`\Delta\mathbf v_j = \mathbf v_j - \mathbf v_e`$ and $`d_j = \lVert \mathbf r_j \rVert`$, with
$`\mathbf v_g = \mathbf 0`$ for the fixed goal. Then:

```math
\boldsymbol\ell_j = \frac{\mathbf r_j}{\max(d_j, 10^{-4})},\qquad
\dot d_j = \frac{\mathbf r_j^\top \Delta\mathbf v_j}{\max(d_j, 10^{-4})},\qquad
\dot{\boldsymbol\ell}_j = \frac{\Delta\mathbf v_j - \dot d_j\,\boldsymbol\ell_j}{\max(d_j, 20\ \mathrm{m})}.
```

- Positive $`\dot d_j`$ means the separation is increasing.
- LOS vectors are in world order $`(x, y, z)`$.
- The vertical axis is $`y`$ in Kin. and $`z`$ in Aero.
- $`L = 10{,}000`$ m.

| Index | Quantity | Entry |
|---|---|---|
| 1 | Goal distance | $`d_g / L`$ |
| 2 | Goal radial range rate | $`\dot d_g`$ / (400 m/s) |
| 3–5 | Goal LOS unit vector | $`\boldsymbol\ell_g`$ |
| 6–8 | Goal LOS-rate vector | $`\dot{\boldsymbol\ell}_g`$ / (0.1 s⁻¹) |
| 9 | Interceptor 1 distance | $`d_{p_1} / L`$ |
| 10 | Interceptor 1 radial range rate | $`\dot d_{p_1}`$ / (400 m/s) |
| 11–13 | Interceptor 1 LOS unit vector | $`\boldsymbol\ell_{p_1}`$ |
| 14–16 | Interceptor 1 LOS-rate vector | $`\dot{\boldsymbol\ell}_{p_1}`$ / (0.1 s⁻¹) |
| 17 | Interceptor 2 distance | $`d_{p_2} / L`$ |
| 18 | Interceptor 2 radial range rate | $`\dot d_{p_2}`$ / (400 m/s) |
| 19–21 | Interceptor 2 LOS unit vector | $`\boldsymbol\ell_{p_2}`$ |
| 22–24 | Interceptor 2 LOS-rate vector | $`\dot{\boldsymbol\ell}_{p_2}`$ / (0.1 s⁻¹) |
| 25 | Evader pitch | $`\theta_e / \pi`$ |
| 26 | Evader yaw | $`\psi_e / \pi`$ |
| 27 | Achieved pitch acceleration | $`a_{e,y}`$ / (100 m/s²) |
| 28 | Achieved yaw acceleration | $`a_{e,z}`$ / (100 m/s²) |

Aero appends ten entries:

| Index | Quantity | Entry |
|---|---|---|
| 29 | Evader speed | $`V_e`$ / (200 m/s) |
| 30 | Evader air density | $`\rho_{\mathrm{air},e} / \rho_{\mathrm{air},0}`$, $`\rho_{\mathrm{air},0} = 1.225`$ kg/m³ |
| 31 | Available pitch acceleration | $`a^{\max}_{e,y} / 100`$ |
| 32 | Available yaw acceleration | $`a^{\max}_{e,z} / 100`$ |
| 33 | Interceptor 1 speed | $`V_{p_1} / [150 \max(0.55, \kappa)]`$ |
| 34 | Interceptor 2 speed | $`V_{p_2} / [150 \max(0.55, \kappa)]`$ |
| 35 | Interceptor 1 acceleration authority | $`a^{\max}_{p_1,y} / 80`$ |
| 36 | Interceptor 2 acceleration authority | $`a^{\max}_{p_2,y} / 80`$ |
| 37 | Evader lateral position | $`[\mathbf p_e]_y / L`$ |
| 38 | Evader altitude error | $`([\mathbf p_e]_z - 2500\ \mathrm{m}) / L`$ |

Here $`a^{\max}`$ is the currently available acceleration.

## Actions

Both action variants use a two-dimensional command ordered (pitch, yaw).

- `pure`: the action is the complete normalized acceleration command.
- `pn_residual`: the action is a residual $`\boldsymbol\delta_t`$. It is combined once with the PN command into the complete
  command. The PN command is not part of the observation.

PN parameters (`pn_control.py`):

| Parameter | Kin. | Aero |
|---|---:|---:|
| Navigation constant $`N`$ | 3 | 3 |
| PN clipping ratio | 1.0 | 0.60 |
| Residual ratio | 0.35 | 0.60 |

## Reward

Symbols follow the reward definition of the paper. The code names are fields of the parameter
dataclass in `<model1>`; `make_params` in `sns_base_env.py` sets the values below.

| Reward term | Code name | Value |
|---|---|---:|
| Goal reward $`B`$ | `R_GOAL` | 1,000 |
| Arrival-time bonus $`E`$ | `goal_time_w` | 1,500 |
| Capture / boundary penalty $`C`$ | `R_CAUGHT`, `R_OOB` | 220 |
| Ground / timeout penalty $`F`$ | `R_CRASH` (Aero), `R_TIMEOUT` | 500 |
| Remaining-distance weight $`D`$ | `timeout_dist_w` | 400 |
| Goal-progress weight | `progress_w` | 2.4 |
| Heading-alignment weight | `align_w` | 1.1 |
| Threat weight | `danger_w` | 0.4 |
| Separation-progress weight | `safety_w` | 0.10 |
| Danger-distance penalty | `danger_dist_penalty_w` | 0.5 |
| Per-step cost | `step_cost` | 0.08 |
| Acceleration cost $`\lambda_a`$ | `ctrl_cost` | 0.08 |
| Command-change cost $`\lambda_j`$ | `jerk_cost_w` | 0.08 |
| Input-square cost $`\lambda_u`$ | literal `0.01 * (uy**2 + uz**2)` in `step` | 0.01 |
| Goal LOS-rate penalty | `los_rate_goal_w` | 0.5 |
| Center-line weights ($`y, z`$) | `centerline_y_w`, `centerline_z_w` | 0.35, 0.35 |
| Aero saturation cost | `aero_sat_cost` | 0.08 |
| Aero energy cost | `energy_cost` | 0.04 |

Both action variants use this reward, computed on the complete command that is actually applied.

### Terminal transitions and selection

The last step includes the same process terms as earlier steps plus one outcome
term (Eqs. 7–8). The timeout term includes the remaining-distance penalty.
The selector uses the complete decoded command for each expert. Eq. 11 is
formed before the selector's own standardization. Each expert uses its own
frozen normalization statistics. Under Eq. 14 the Gym window reward is the
sum of the executed task rewards, including any terminal reward exactly once.
