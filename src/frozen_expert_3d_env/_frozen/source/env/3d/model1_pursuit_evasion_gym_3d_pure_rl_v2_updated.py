# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:
    import gym  # type: ignore
    from gym import spaces  # type: ignore


# Wrap an angle to [-pi, pi].
def _wrap_pi(x: float) -> float:
    return (x + math.pi) % (2 * math.pi) - math.pi

# Clamp a scalar to [lo, hi].
def _clip(x: float, lo: float, hi: float) -> float:
    return float(min(max(x, lo), hi))

# Unit direction from pitch theta and yaw psi; Y is altitude.
def _dir_from_angles(theta: float, psi: float) -> np.ndarray:
    cth = math.cos(theta)
    return np.array([
        cth * math.cos(psi),  # X component.
        math.sin(theta),      # Y component (altitude).
        -cth * math.sin(psi), # Z component.
    ], dtype=np.float32)

# Pitch and yaw of a line-of-sight vector.
def _los_angles(vec: np.ndarray) -> tuple[float, float]:
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    # Projection onto the horizontal X-Z plane.
    r_h = math.hypot(x, z)
    # Pitch from altitude and horizontal distance.
    theta = math.atan2(y, max(1e-9, r_h))
    # Yaw follows the negative-Z convention.
    psi = math.atan2(-z, x)
    return theta, psi


@dataclass
class PursuitEvasion3DNoPNParams:
    # Simulation timing.
    dt: float = 0.05  # Physical time step in seconds.

    # Evader parameters.
    v_e: float = 200.0        # Constant evader speed.
    tau_ey: float = 0.2       # Y acceleration time constant.
    tau_ez: float = 0.2       # Z acceleration time constant.
    a_max_ey: float = 100.0   # Y acceleration limit.
    a_max_ez: float = 100.0   # Z acceleration limit.
    theta_e_limit: float = math.radians(80.0) # Evader pitch limit (80 degrees).

    # Pursuer parameters and control limits.
    v_p_base: float = 150.0   # Base pursuer speed.
    a_max_py: float = 80.0    # Pursuer Y acceleration limit.
    a_max_pz: float = 80.0    # Pursuer Z acceleration limit.
    theta_p_limit: float = math.radians(80.0) # Pursuer pitch limit.

    # Geometry and environment parameters.
    bound_r: float = 12000.0  # Out-of-bounds radius.
    capture_r: float = 80.0   # Capture radius.
    goal_pos: tuple[float, float, float] = (9000.0, 0.0, 0.0) # Evader goal position.
    goal_r: float = 300.0     # Goal arrival radius.
    scale: float = 10000.0    # Distance normalization scale.

    # Terminal reward parameters.
    R_GOAL: float = 1000.0    # Goal reward.
    R_CAUGHT: float = 220.0   # Capture penalty.
    R_OOB: float = 220.0      # Out-of-bounds penalty.
    R_TIMEOUT: float = 500.0  # Timeout penalty.
    goal_time_w: float = 1000.0 # Early-arrival bonus weight.
    timeout_dist_w: float = 400.0 # Remaining-distance penalty at timeout.

    # Control effort and smoothness penalties.
    step_cost: float = 0.05   # Per-step cost.
    ctrl_cost: float = 0.08   # Control magnitude penalty.
    jerk_cost_w: float = 0.08 # Command-change (jerk) penalty.

    # Reward shaping weights.
    progress_w: float = 1.5   # Goal progress reward.
    align_w: float = 0.8      # Velocity-to-goal alignment reward.
    los_rate_goal_w: float = 0.5 # Goal LOS-rate penalty.
    centerline_y_w: float = 0.35 # Y centerline penalty.
    centerline_z_w: float = 0.35 # Z centerline penalty.
    safety_w: float = 0.25    # Pursuer separation reward.

    danger_r: float = 1500.0  # Danger radius.
    danger_w: float = 1.0     # Evasive turn reward inside danger radius.
    danger_dist_penalty_w: float = 0.5 # Distance-based danger penalty.


class _Core3DNoPN:
    """Core 1-vs-2 kinematic pursuit-evasion simulation with direct RL acceleration inputs.


"""
    def __init__(self, p: PursuitEvasion3DNoPNParams):
        self.p = p
        self.steps = 0 # Physical step counter.

        # Evader state.
        self.e_pos = np.zeros(3, dtype=np.float32) # Evader position (x, y, z).
        self.theta_e = 0.0 # Evader pitch.
        self.psi_e = 0.0   # Evader yaw.
        self.a_ey = 0.0    # Actual Y acceleration after actuator lag.
        self.a_ez = 0.0    # Actual Z acceleration after actuator lag.

        # Two pursuer states.
        self.p_pos = np.zeros((2, 3), dtype=np.float32) # Pursuer positions.
        self.theta_p = np.zeros(2, dtype=np.float32)    # Pursuer pitch angles.
        self.psi_p = np.zeros(2, dtype=np.float32)      # Pursuer yaw angles.

        # Relative-motion features.
        self.cr_g = 0.0 # Goal radial range rate.
        self.los_g = np.zeros(3, dtype=np.float32) # Goal LOS unit vector.
        self.los_rate_g = np.zeros(3, dtype=np.float32) # Goal LOS-rate vector.

        self.cr_1 = 0.0 # Pursuer 1 radial range rate.
        self.cr_2 = 0.0 # Pursuer 2 radial range rate.
        self.los_rate_1 = np.zeros(3, dtype=np.float32) # Pursuer 1 LOS-rate vector.
        self.los_rate_2 = np.zeros(3, dtype=np.float32) # Pursuer 2 LOS-rate vector.

        self.prev_a_cmd = np.zeros(2, dtype=np.float32) # Previous command for the jerk penalty.
        self.obs = np.zeros(28, dtype=np.float32)       # The 28-dimensional observation vector.

        # Previous reward-shaping state.
        self.prev_d_goal = 0.0
        self.prev_d1 = 0.0
        self.prev_d2 = 0.0
        self.prev_dmin = 0.0
        self.prev_abs_y = 0.0
        self.prev_abs_z = 0.0

    def reset(self, rng: np.random.Generator, difficulty: float = 1.0) -> np.ndarray:
        """Initialize symmetric 1-vs-2 geometry and headings with the original random streams.






"""
        self.steps = 0
        self.a_ey = 0.0
        self.a_ez = 0.0
        self.prev_a_cmd[:] = 0.0

        goal = np.array(self.p.goal_pos, dtype=np.float32)

        # Initial evader positions lie on the x=0 plane.
        # Pursuers start on x=3000, symmetrically about the centerline.
        y_e = float(rng.uniform(-1500.0, 1500.0))
        z_e = float(rng.uniform(-1500.0, 1500.0))
        self.e_pos = np.array([0.0, y_e, z_e], dtype=np.float32)

        x_p = 3000.0
        y_center = float(rng.uniform(-400.0, 400.0))
        z_center = float(rng.uniform(-400.0, 400.0))
        y_sep = float(rng.uniform(800.0, 1700.0))
        z_sep = float(rng.uniform(800.0, 1700.0))

        self.p_pos[0] = np.array([x_p, y_center + y_sep, z_center + z_sep], dtype=np.float32)
        self.p_pos[1] = np.array([x_p, y_center - y_sep, z_center - z_sep], dtype=np.float32)

        # Point the evader toward the goal with a random yaw perturbation.
        _, ps = _los_angles(goal - self.e_pos)
        self.theta_e = 0.0
        self.psi_e = _wrap_pi(ps + float(rng.uniform(-math.radians(50.0), math.radians(50.0))))

        # Point each pursuer directly toward the evader.
        for k in range(2):
            thp, psp = _los_angles(self.e_pos - self.p_pos[k])
            self.theta_p[k] = _clip(thp, -self.p.theta_p_limit, self.p.theta_p_limit)
            self.psi_p[k] = _wrap_pi(psp)

        d_goal = float(np.linalg.norm(self.e_pos - goal))
        d1 = float(np.linalg.norm(self.e_pos - self.p_pos[0]))
        d2 = float(np.linalg.norm(self.e_pos - self.p_pos[1]))
        dmin = min(d1, d2)

        self.prev_d_goal = d_goal
        self.prev_d1 = d1
        self.prev_d2 = d2
        self.prev_dmin = dmin
        self.prev_abs_y = abs(float(self.e_pos[1]))
        self.prev_abs_z = abs(float(self.e_pos[2]))

        self._update_obs(d_goal, d1, d2, difficulty)
        return self.obs.copy()

    def _update_obs(self, d_goal: float, d1: float, d2: float, difficulty: float = 1.0) -> None:
        """Assemble the 28 continuous, scaled observation entries consumed by the policy.


"""
        p = self.p
        goal = np.array(p.goal_pos, dtype=np.float32)

        # Evader velocity from its constant speed and heading.
        v_e_vec = p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        # Pursuer speeds are scaled by scenario difficulty.
        v_p = float(p.v_p_base * difficulty)
        v_p1_vec = v_p * _dir_from_angles(float(self.theta_p[0]), float(self.psi_p[0]))
        v_p2_vec = v_p * _dir_from_angles(float(self.theta_p[1]), float(self.psi_p[1]))

        # Relative-motion and LOS features.
        def get_kinematics(pos_target, vel_target, d_target):
            rel_pos = pos_target - self.e_pos      # Relative position.
            rel_vel = vel_target - v_e_vec         # Relative velocity.
            dist = max(d_target, 1e-4)
            los_unit = rel_pos / dist              # LOS unit vector.
            closing_rate = float(np.dot(rel_pos, rel_vel) / dist) # Radial range rate; positive means separation increases.
            safe_dist = max(d_target, 20.0)
            # LOS-rate vector from transverse relative velocity.
            los_rate_vec = (rel_vel - closing_rate * los_unit) / safe_dist
            return closing_rate, los_unit, los_rate_vec

        # Features for the goal and both pursuers.
        self.cr_g, self.los_g, self.los_rate_g = get_kinematics(goal, np.zeros(3, dtype=np.float32), d_goal)
        self.cr_1, los_1, self.los_rate_1 = get_kinematics(self.p_pos[0], v_p1_vec, d1)
        self.cr_2, los_2, self.los_rate_2 = get_kinematics(self.p_pos[1], v_p2_vec, d2)

        # Concatenate and scale the 28 observation entries.
        self.obs = np.concatenate([
            [d_goal / p.scale, self.cr_g / 400.0], self.los_g, self.los_rate_g / 0.1, # Goal features (8).
            [d1 / p.scale, self.cr_1 / 400.0], los_1, self.los_rate_1 / 0.1,          # Pursuer 1 features (8).
            [d2 / p.scale, self.cr_2 / 400.0], los_2, self.los_rate_2 / 0.1,          # Pursuer 2 features (8).
            [float(self.theta_e / math.pi), float(self.psi_e / math.pi)],             # Evader pitch and yaw (2).
            [float(self.a_ey / p.a_max_ey), float(self.a_ez / p.a_max_ez)],           # Evader actual accelerations (2).
        ]).astype(np.float32)

    def step(self, uy: float, uz: float, difficulty: float = 1.0):
        """Advance the core using normalized Y and Z acceleration commands in [-1, 1].



"""
        self.steps += 1
        p = self.p
        goal = np.array(p.goal_pos, dtype=np.float32)

        # Clip normalized control inputs.
        uy = float(np.clip(uy, -1.0, 1.0))
        uz = float(np.clip(uz, -1.0, 1.0))
        # Decode physical acceleration commands.
        ay_cmd = uy * p.a_max_ey
        az_cmd = uz * p.a_max_ez

        # Penalize command changes to encourage smooth control.
        jerk_cost = 0.5 * ((az_cmd - self.prev_a_cmd[0]) ** 2 + (ay_cmd - self.prev_a_cmd[1]) ** 2) / (p.a_max_ez ** 2)
        self.prev_a_cmd = np.array([az_cmd, ay_cmd], dtype=np.float32)

        # Evader dynamics.
        # First-order actuator lag.
        self.a_ey += p.dt * (ay_cmd - self.a_ey) / p.tau_ey
        self.a_ez += p.dt * (az_cmd - self.a_ez) / p.tau_ez
        self.a_ey = float(np.clip(self.a_ey, -p.a_max_ey, p.a_max_ey))
        self.a_ez = float(np.clip(self.a_ez, -p.a_max_ez, p.a_max_ez))

        # Heading rates from acceleration and speed.
        cth = max(1e-6, math.cos(float(self.theta_e)))
        theta_dot = self.a_ey / max(1e-6, p.v_e)
        psi_dot = -self.a_ez / max(1e-6, p.v_e * cth)

        # Forward-integrate position.
        self.theta_e = _clip(float(self.theta_e) + p.dt * theta_dot, -p.theta_e_limit, p.theta_e_limit)
        self.psi_e = _wrap_pi(float(self.psi_e) + p.dt * psi_dot)
        self.e_pos = self.e_pos + p.dt * p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        # Pursuer state update.
        v_p = float(p.v_p_base * difficulty)
        N_pursuer = 3.0 # Pursuer proportional navigation with N=3.
        ve_vec = p.v_e * _dir_from_angles(float(self.theta_e), float(self.psi_e))

        for k in range(2):
            vp_vec = v_p * _dir_from_angles(float(self.theta_p[k]), float(self.psi_p[k]))
            dx = float(self.e_pos[0] - self.p_pos[k, 0])
            dy = float(self.e_pos[1] - self.p_pos[k, 1])
            dz = float(self.e_pos[2] - self.p_pos[k, 2])
            dvx = float(ve_vec[0] - vp_vec[0])
            dvy = float(ve_vec[1] - vp_vec[1])
            dvz = float(ve_vec[2] - vp_vec[2])

            r_sq = max(dx ** 2 + dy ** 2 + dz ** 2, 1e-6)
            r_xz_sq = max(dx ** 2 + dz ** 2, 1e-6)
            r_xz = math.sqrt(r_xz_sq)

            ps_los_rate = (dz * dvx - dx * dvz) / r_xz_sq
            r_xz_dot = (dx * dvx + dz * dvz) / max(r_xz, 1e-6)
            th_los_rate = (r_xz * dvy - dy * r_xz_dot) / r_sq

            th_rate_cmd = N_pursuer * th_los_rate
            ps_rate_cmd = N_pursuer * ps_los_rate

            cth_p = max(1e-6, math.cos(float(self.theta_p[k])))
            ay_cmd_p = float(np.clip(v_p * th_rate_cmd, -p.a_max_py, p.a_max_py))
            az_cmd_p = float(np.clip(-v_p * cth_p * ps_rate_cmd, -p.a_max_pz, p.a_max_pz))


            th_rate_p = ay_cmd_p / max(1e-6, v_p)
            ps_rate_p = -az_cmd_p / max(1e-6, v_p * cth_p)

            self.theta_p[k] = _clip(float(self.theta_p[k]) + p.dt * th_rate_p, -p.theta_p_limit, p.theta_p_limit)
            self.psi_p[k] = _wrap_pi(float(self.psi_p[k]) + p.dt * ps_rate_p)
            self.p_pos[k] = self.p_pos[k] + p.dt * v_p * _dir_from_angles(float(self.theta_p[k]), float(self.psi_p[k]))

        # Update ranges and relative-motion features after integration.
        d_goal = float(np.linalg.norm(self.e_pos - goal))
        d1 = float(np.linalg.norm(self.e_pos - self.p_pos[0]))
        d2 = float(np.linalg.norm(self.e_pos - self.p_pos[1]))
        dmin = min(d1, d2)

        # Terminal conditions.
        done_goal = bool(d_goal <= p.goal_r)  # Goal reached.
        done_caught = bool((d1 <= p.capture_r) or (d2 <= p.capture_r)) # Captured by either pursuer.
        done_oob = bool(float(np.linalg.norm(self.e_pos)) > p.bound_r) # Out of bounds.

        self._update_obs(d_goal, d1, d2, difficulty)

        # Reward components.
        reward = 0.0
        if done_oob:
            reward -= p.R_OOB     # Apply the terminal reward once.
        elif done_goal:
            reward += p.R_GOAL    # Goal bonus.
        elif done_caught:
            reward -= p.R_CAUGHT  # Failure penalty.
        else:
            reward -= p.step_cost # Per-step time cost.

            # Reward velocity alignment with the goal.
            v_e_unit = ve_vec / max(p.v_e, 1e-6)
            alignment = float(np.dot(v_e_unit, self.los_g))
            reward += p.align_w * (alignment - 1.0)

            # Reward reduction in goal distance.
            reward += p.progress_w * ((self.prev_d_goal - d_goal) / max(1e-6, p.v_e * p.dt))

            # Penalize goal LOS rotation.
            los_rate_mag_goal = float(np.linalg.norm(self.los_rate_g))
            reward -= p.los_rate_goal_w * min(los_rate_mag_goal, 2.0)

            # Centerline shaping.
            abs_y_now = abs(float(self.e_pos[1]))
            abs_z_now = abs(float(self.e_pos[2]))
            reward += p.centerline_y_w * ((self.prev_abs_y - abs_y_now) / max(1e-6, p.scale))
            reward += p.centerline_z_w * ((self.prev_abs_z - abs_z_now) / max(1e-6, p.scale))

            # Reward safe separation from pursuers.
            reward += p.safety_w * ((dmin - self.prev_dmin) / max(1e-6, p.scale))

            improving_1 = (d1 - self.prev_d1) > 0.0
            improving_2 = (d2 - self.prev_d2) > 0.0

            # Evasive shaping inside the danger radius.
            if self.cr_1 < 0 and d1 < p.danger_r:
                urgency = math.exp(-d1 / 1000.0)
                if improving_1:
                    reward += float(np.linalg.norm(self.los_rate_1)) * urgency * p.danger_w
                # Penalize close encounters.
                reward -= p.danger_dist_penalty_w / (d1 / 100.0 + 1.0)

            if self.cr_2 < 0 and d2 < p.danger_r:
                urgency = math.exp(-d2 / 1000.0)
                if improving_2:
                    reward += float(np.linalg.norm(self.los_rate_2)) * urgency * p.danger_w
                reward -= p.danger_dist_penalty_w / (d2 / 100.0 + 1.0)

            # Control and jerk penalties.
            reward -= p.ctrl_cost * ((self.a_ey / p.a_max_ey) ** 2 + (self.a_ez / p.a_max_ez) ** 2)
            reward -= p.jerk_cost_w * jerk_cost
            reward -= 0.01 * (uy ** 2 + uz ** 2)

        # Diagnostic reward information.
        self.prev_d_goal = d_goal
        self.prev_d1 = d1
        self.prev_d2 = d2
        self.prev_dmin = dmin
        self.prev_abs_y = abs(float(self.e_pos[1]))
        self.prev_abs_z = abs(float(self.e_pos[2]))

        extra = {
            'd_goal': d_goal, 'd1': d1, 'd2': d2, 'dmin': dmin,
            'difficulty': float(difficulty), 'uy': uy, 'uz': uz,
            'ay_cmd': float(ay_cmd), 'az_cmd': float(az_cmd),
            'theta_e': float(self.theta_e), 'psi_e': float(self.psi_e),
            'a_ey': float(self.a_ey), 'a_ez': float(self.a_ez),
        }
        return self.obs.copy(), float(reward), done_goal, done_caught, done_oob, extra


class PursuitEvasionEnv(gym.Env):
    """Gymnasium interface exposing the action space, observation space, reset, and step.


"""
    metadata = {'render_modes': []}

    def __init__(self, max_episode_steps: int = 2000, difficulty: float = 1.0, eval_mode: bool = False, params=None):
        super().__init__()
        self.max_episode_steps = int(max_episode_steps)
        self.difficulty = float(difficulty)
        self.eval_mode = bool(eval_mode)
        self.params = params if params is not None else PursuitEvasion3DNoPNParams()
        self.core = _Core3DNoPN(self.params)

        # Two normalized action coordinates for RL policies.
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        # The policy observes 28 scalar entries.
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(28,), dtype=np.float32)

        self._rng = np.random.default_rng()
        self._step_count = 0

    # Initialize parameters and simulation core.
    def set_difficulty(self, difficulty: float) -> None:
        self.difficulty = float(difficulty)

    def get_goal_r(self) -> float:
        return float(self.params.goal_r)

    def set_goal_r(self, new_r: float) -> None:
        self.params.goal_r = float(new_r)

    # Reset the episode and return the initial observation.
    def reset(self, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
            random.seed(int(seed))
            np.random.seed(int(seed))
        self._step_count = 0
        obs = self.core.reset(self._rng, self.difficulty)
        return obs, {'done_goal': False, 'done_caught': False, 'done_oob': False}

    # Advance the environment by one physical step.
    def step(self, action):
        self._step_count += 1
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        uy = float(act[0]) if act.shape[0] > 0 else 0.0
        uz = float(act[1]) if act.shape[0] > 1 else 0.0

        obs, r, done_goal, done_caught, done_oob, extra = self.core.step(uy=uy, uz=uz, difficulty=self.difficulty)

        terminated = bool(done_goal or done_caught)
        time_limit = bool(self._step_count >= self.max_episode_steps)
        truncated = bool(done_oob or (time_limit and not terminated))
        info = {'done_goal': done_goal, 'done_caught': done_caught, 'done_oob': done_oob, **extra}

        # Arrival bonus uses the remaining episode time.
        if done_goal and self.params.goal_time_w > 0:
            remaining = float(self.max_episode_steps - self._step_count)
            r += float(self.params.goal_time_w) * (remaining / float(self.max_episode_steps))

        # Timeout shaping applies when neither arrival nor capture has occurred.
        if time_limit and (not terminated) and (not done_oob):
            info['TimeLimit.truncated'] = True
            info['done_timeout'] = True
            r -= float(self.params.R_TIMEOUT)
            if self.params.timeout_dist_w > 0:
                d_goal = float(extra.get('d_goal', 0.0))
                r -= float(self.params.timeout_dist_w) * (d_goal / float(self.params.scale))

        return obs, r, terminated, truncated, info

    def close(self):
        return None
