"""Medium-only reward/structure factorial and residual-authority follow-up."""
from __future__ import annotations
import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import hashlib
import json
import pickle
import random
try:
    import resource
except ImportError:
    resource = None
import sys
import time
import traceback
from functools import partial
from pathlib import Path
import numpy as np

PACKAGE = Path(__file__).resolve().parent
ROOT = Path.cwd()
import gymnasium as gym
from .physics import E, command, PN_CONFIG
from .noise import corrupt_observation, make_noise_rng
from .validation import validate_lowlevel_config


def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    if isinstance(value, (str, int, float, bool, type(None))): return value
    return repr(value)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def physical(env, obs):
    base = env.unwrapped; core = base.core
    fields = ["e_pos", "p_pos", "theta_e", "psi_e", "theta_p", "psi_p", "v_e", "v_p",
              "a_ey", "a_ez", "prev_a_cmd", "prev_d_goal", "prev_d1", "prev_d2", "prev_dmin", "t"]
    data = {k: plain(getattr(core, k)) for k in fields if hasattr(core, k)}
    data.update(obs=plain(obs), params=plain(vars(core.p)),
                scenario_rng=plain(env.rng.bit_generator.state),
                base_rng=plain(base.np_random.bit_generator.state))
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return {"sha256": hashlib.sha256(encoded.encode()).hexdigest(), "state": data}


def complete_action(env, action, cfg):
    """The policy outputs a residual; the unmodified core receives one full command."""
    if cfg["variant"] == "pure":
        return np.clip(np.asarray(action), -1., 1.).astype(np.float32), None
    assert cfg["variant"] == "pn_residual"
    core = env.unwrapped.core
    detail = command(core, action, cfg["domain"], cfg["pn_config"]["residual_ratio"])
    p = core.p
    structural = np.array([p.a_max_ey, p.a_max_ez] if cfg["domain"] == "3d" else [p.a_struct_ey, p.a_struct_ez], dtype=float)
    full = np.clip(detail["command_before_limits"] / structural, -1., 1.).astype(np.float32)
    return full, detail


class RecordedEnv(gym.Wrapper):
    def __init__(self, cfg, worker, out):
        self.cfg, self.worker = cfg, worker
        self.worker_seed = cfg["worker_seeds"][worker]
        assert cfg["train_band"] in ("easy", "medium"), "Hard training is prohibited"
        super().__init__(E.make_env(cfg["domain"], cfg["reward_variant"], cfg["train_band"], seed=self.worker_seed))
        self.out = Path(out); self.out.mkdir(parents=True, exist_ok=True)
        self.log = (self.out / f"worker{worker}.jsonl").open("a", encoding="utf-8", buffering=1)
        self.episode = -1; self.total_steps = 0; self.total_episodes = 0
        self.current = None; self.raw = None

    def measured(self):
        return corrupt_observation(np.asarray(self.raw, np.float32).copy(), self.noise_rng, self.cfg["noise_level"])

    def reset(self, *, seed=None, options=None):
        self.raw, info = self.env.reset(seed=seed, options=options)
        self.episode += 1
        self.noise_rng = make_noise_rng(self.cfg["noise_seed"] + self.worker * 7919, self.episode)
        self.current = {"job_id": self.cfg["job_id"], "worker": self.worker, "worker_seed": self.worker_seed,
                        "episode": self.episode, "reset_seed": seed, "initial": physical(self.env, self.raw),
                        "physical_steps": 0, "decisions": 0, "reward": 0., "action_saturated_components": 0,
                        "pn_saturated_decisions": 0, "command_saturated_decisions": 0,
                        "pn_l2_sum": 0., "residual_scaled_l2_sum": 0., "complete_action_l2_sum": 0.,
                        "effective_residual_l2_sum": 0., "effective_residual_abs_sum": 0.,
                        "residual_abs_sum": 0., "authority_component_count": 0,
                        "pn_config": self.cfg["pn_config"],
                        "action_structure": self.cfg["action_structure"],
                        "reward_variant": self.cfg["reward_variant"],
                        "action_contract": self.cfg["action_contract"]}
        return self.measured(), info

    def step(self, action):
        full, detail = complete_action(self.env, action, self.cfg)
        self.raw, reward, terminated, truncated, info = self.env.step(full)
        self.current["last_raw_actor_action"] = plain(action)
        self.current["last_complete_action"] = plain(full)
        self.current["complete_action_l2_sum"] += float(np.dot(full, full))
        if detail is not None:
            self.current["pn_saturated_decisions"] += int(np.any(np.abs(detail["pn_raw"]) > PN_CONFIG[self.cfg["domain"]]["pn_clip_ratio"]*detail["limits"]+1e-6))
            self.current["command_saturated_decisions"] += int(np.any(np.abs(detail["command_before_limits"]) > detail["limits"]+1e-6))
            self.current["pn_l2_sum"] += float(np.dot(detail["pn_command"], detail["pn_command"]))
            self.current["residual_scaled_l2_sum"] += float(np.dot(detail["residual_scaled"], detail["residual_scaled"]))
            effective = detail["command_applied_expected"] - np.clip(detail["pn_command"], -detail["limits"], detail["limits"])
            self.current["effective_residual_l2_sum"] += float(np.dot(effective, effective))
            self.current["effective_residual_abs_sum"] += float(np.abs(effective).sum())
            self.current["residual_abs_sum"] += float(np.abs(detail["residual_scaled"]).sum())
            self.current["authority_component_count"] += int(len(effective))
        self.total_steps += 1; self.current["physical_steps"] += 1
        self.current["decisions"] += 1; self.current["reward"] += float(reward)
        self.current["action_saturated_components"] += int(np.count_nonzero(np.abs(full) >= .999))
        info = dict(info)
        if terminated or truncated:
            row = dict(self.current, terminated=bool(terminated), truncated=bool(truncated),
                       terminal=physical(self.env, self.raw), success=int(info.get("done_goal", False)),
                       terminal_info=plain(info), switches=0,
                       expert_counts=[self.current["physical_steps"] if self.cfg["variant"] == "pure" else 0,
                                      self.current["physical_steps"] if self.cfg["variant"] == "pn_residual" else 0])
            self.log.write(json.dumps(plain(row), ensure_ascii=False) + "\n")
            info["episode"] = {"r": self.current["reward"], "l": self.current["physical_steps"], "t": 0.}
            self.total_episodes += 1
        return self.measured(), reward, terminated, truncated, info

    def audit_tail(self):
        return {"worker": self.worker, "total_steps": self.total_steps, "completed_episodes": self.total_episodes,
                "tail": dict(self.current, current=physical(self.env, self.raw)) if self.current else None}

    def recovery_state(self):
        # Captures current physical state, scenario/base RNG, and measurement RNG.
        # Stored for diagnosis; exact continuation is not claimed without an audited restorer.
        import cloudpickle
        return cloudpickle.dumps({"env": self.env, "raw": self.raw, "noise_rng": getattr(self, "noise_rng", None),
                                  "episode": self.episode, "current": self.current,
                                  "total_steps": self.total_steps, "total_episodes": self.total_episodes})

    def close(self):
        self.log.close(); super().close()


def factory(cfg, worker, out): return RecordedEnv(cfg, worker, out)


class BudgetReached(Exception): pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Short integration run, not a formal result')
    args = parser.parse_args(); config_path = Path(args.config)
    cfg = json.loads(config_path.read_text(encoding='utf-8'))
    validate_lowlevel_config(cfg)
    if args.smoke:
        cfg = dict(cfg, job_id='smoke_'+cfg['job_id'], physical_budget=256, n_envs=2,
                   development_episodes=2, smoke_only=True, vector_backend='dummy')
        cfg['ppo'] = dict(cfg['ppo'], n_steps=64, batch_size=64, n_epochs=2)
    if args.output is not None: cfg['output'] = str(args.output)
    out = ROOT / cfg['output']
    out.mkdir(parents=True, exist_ok=False)
    import torch
    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, DummyVecEnv
    began = time.time()
    state = dict(status="preflight", job_id=cfg["job_id"], pid=os.getpid(), config=cfg,
                 config_sha256=sha(config_path), code_sha256=sha(__file__), physical_steps=0,
                 requested_physical_steps=cfg["physical_budget"], started_unix=began,
                 counters_units={"physical_steps": "environment transitions", "macro_steps": "one for each direct action"},
                 action_structure=cfg["action_structure"], reward_variant=cfg["reward_variant"],
                 pn_config=cfg["pn_config"], study=cfg["study"],
                 main_selected_model_replacement=False)
    state["source_hashes"] = {str(p.relative_to(PACKAGE)): sha(p) for p in
        [Path(__file__), PACKAGE/"noise.py", PACKAGE/"noise_spec.json", PACKAGE/"physics.py"] + list(PACKAGE.glob("*.py"))}
    def report():
        state.update(updated_unix=time.time(), wall_s=time.time()-began,
                     peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024. if resource is not None else None)
        atomic(out / "state.json", state)
    report(); raw = norm = None
    try:
        factories = [partial(factory, cfg, i, out / "episodes") for i in range(cfg["n_envs"])]
        raw = DummyVecEnv(factories) if cfg.get("vector_backend") == "dummy" else SubprocVecEnv(factories, start_method=cfg.get("start_method", "spawn"))
        raw.seed(cfg["reset_seed"])
        norm = VecNormalize(raw, norm_obs=True, norm_reward=True, clip_obs=10.)
        p = cfg["ppo"]
        model = PPO("MlpPolicy", norm, seed=cfg["model_seed"], device="cpu", verbose=0,
                    learning_rate=p["learning_rate"], gamma=p["gamma"], gae_lambda=p["gae_lambda"],
                    n_steps=p["n_steps"], batch_size=p["batch_size"], n_epochs=p["n_epochs"],
                    ent_coef=p["ent_coef"], clip_range=p["clip_range"],
                    policy_kwargs={"net_arch": {"pi": [cfg["width"]]*2, "vf": [cfg["width"]]*2}})
        # PPO construction seeds the VecEnv with model_seed. Apply the declared
        # base-reset stream afterward so the recorded reset_seed is actually used.
        raw.seed(cfg["reset_seed"])
        state["actual_initial_reset_seeds"] = [cfg["reset_seed"]+i for i in range(cfg["n_envs"])]
        state["reset_seed_ordering"] = "explicit_after_PPO_constructor_before_first_learn_reset"
        state["actor_parameters"] = sum(x.numel() for name, x in model.policy.named_parameters()
                                              if name.startswith("mlp_extractor.policy_net") or name.startswith("action_net") or name == "log_std")
        state["total_policy_parameters"] = sum(x.numel() for x in model.policy.parameters())
        state["parameter_match"] = cfg.get("parameter_match")
        expected_actor = cfg["width"]**2 + (int(model.observation_space.shape[0])+4)*cfg["width"] + 4
        assert state["actor_parameters"] == expected_actor
        budget = cfg["physical_budget"]; interval = cfg["checkpoint_physical_interval"]
        metrics = (out / "metrics.jsonl").open("a", encoding="utf-8", buffering=1)

        def development(tag):
            # Fixed Medium development only. No final test or Hard case is accessed.
            import random, torch
            saved_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
            ev = E.make_env(cfg["domain"], cfg["reward_variant"], "medium", seed=cfg["development_scenario_seed"])
            successes = 0; steps = 0; rows = []
            try:
                for i in range(cfg["development_episodes"]):
                    obs, _ = ev.reset(seed=cfg["development_reset_seed"]+i)
                    nrng = make_noise_rng(cfg["noise_seed"]+500000, i)
                    initial = physical(ev, obs); done = False; n = 0
                    while not done:
                        measured = corrupt_observation(np.asarray(obs, np.float32).copy(), nrng, cfg["noise_level"])
                        action = model.predict(norm.normalize_obs(measured[None, :]), deterministic=True)[0][0]
                        full, detail = complete_action(ev, action, cfg)
                        obs, _, term, trunc, info = ev.step(full); n += 1; done = term or trunc
                    success = int(info.get("done_goal", False)); successes += success; steps += n
                    rows.append({"case_id": i, "initial": initial, "success": success, "physical_steps": n,
                                 "terminated": bool(term), "truncated": bool(trunc), "terminal_info": plain(info)})
            finally:
                ev.close()
                random.setstate(saved_rng[0]); np.random.set_state(saved_rng[1]); torch.set_rng_state(saved_rng[2])
            atomic(out / (tag + "_development.json"), {"band": "medium", "n": len(rows), "success": successes,
                    "physical_steps": steps, "rows": rows, "training_steps_excluded": True})
            state["development_evaluation_physical_steps"] = state.get("development_evaluation_physical_steps", 0) + steps
            return {"n": len(rows), "success": successes, "physical_steps": steps}

        def snapshot(tag, evaluate=True):
            model.save(out / (tag+".zip")); norm.save(out / (tag+"_vecnorm.pkl"))
            recovery = {"python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                        "torch_rng": torch.get_rng_state(), "normalizer": norm.__getstate__(),
                        "workers": raw.env_method("recovery_state"), "model_num_timesteps": model.num_timesteps,
                        "optimizer_in_model_zip": True, "automatic_resume": False}
            with (out / (tag+"_recovery.pkl")).open("wb") as f: pickle.dump(recovery, f, protocol=5)
            saved = {"physical_steps": int(model.num_timesteps), "updates": int(model._n_updates),
                     "model_sha256": sha(out/(tag+".zip")), "normalizer_sha256": sha(out/(tag+"_vecnorm.pkl")),
                     "recovery_sha256": sha(out/(tag+"_recovery.pkl"))}
            if evaluate: saved["development"] = development(tag)
            atomic(out / (tag+".json"), saved)
            return saved

        class Tracker(BaseCallback):
            def __init__(self): super().__init__(); self.next_checkpoint = interval
            def _on_step(self):
                state["physical_steps"] = int(self.num_timesteps)
                return True
            def _on_rollout_start(self):
                state.update(physical_steps=int(self.num_timesteps), macro_steps=int(self.num_timesteps),
                             updates=int(self.model._n_updates))
                if self.num_timesteps >= budget: raise BudgetReached()
                if self.num_timesteps >= self.next_checkpoint:
                    snapshot("ckpt_"+str(self.num_timesteps)); self.next_checkpoint += interval
                recent = list(self.model.ep_info_buffer)
                row = {"physical_steps": int(self.num_timesteps), "macro_steps": int(self.num_timesteps),
                       "updates": int(self.model._n_updates), "wall_s": time.time()-began,
                       "episode_reward_mean": float(np.mean([e["r"] for e in recent])) if recent else None,
                       "episode_length_mean": float(np.mean([e["l"] for e in recent])) if recent else None,
                       "train_metrics": plain(getattr(self.model.logger, "name_to_value", {}))}
                metrics.write(json.dumps(row)+"\n"); report()

        snapshot("initial", evaluate=False); state["status"] = "running"; report()
        try: model.learn(total_timesteps=max(budget*2, cfg["n_envs"]*p["n_steps"]+1), callback=Tracker())
        except BudgetReached: pass
        actual = int(model.num_timesteps)
        assert budget <= actual <= budget + cfg["n_envs"]*p["n_steps"]-1
        tails = raw.env_method("audit_tail")
        assert sum(t["total_steps"] for t in tails) == actual
        completed_steps = 0; completed_episodes = 0
        for logfile in (out/"episodes").glob("worker*.jsonl"):
            with logfile.open(encoding="utf-8") as f:
                for line in f:
                    row = json.loads(line); completed_steps += row["physical_steps"]; completed_episodes += 1
        assert completed_steps + sum(t["tail"]["physical_steps"] for t in tails) == actual
        assert completed_episodes == sum(t["completed_episodes"] for t in tails)
        actual_first_resets = []
        for worker in range(cfg["n_envs"]):
            logfile = out/"episodes"/f"worker{worker}.jsonl"
            with logfile.open(encoding="utf-8") as f:
                first = next((json.loads(line) for line in f if line.strip()), None)
            if first is None:
                first = next(t["tail"] for t in tails if t["worker"] == worker)
            assert first["episode"] == 0
            assert first["reset_seed"] == cfg["reset_seed"]+worker
            actual_first_resets.append(first["reset_seed"])
        state["recorded_initial_reset_seeds"] = actual_first_resets
        state["reset_seed_verified"] = True
        atomic(out / "tails.json", tails)
        final = snapshot("final")
        loaded = PPO.load(out / "final.zip", device="cpu")
        for k, tensor in model.policy.state_dict().items():
            assert torch.equal(tensor.cpu(), loaded.policy.state_dict()[k].cpu())
        dummy = DummyVecEnv([lambda: E.make_env(cfg["domain"], cfg["reward_variant"], cfg["train_band"], seed=99)])
        restored = VecNormalize.load(out / "final_vecnorm.pkl", dummy)
        assert np.array_equal(restored.obs_rms.mean, norm.obs_rms.mean)
        assert np.array_equal(restored.obs_rms.var, norm.obs_rms.var)
        assert float(restored.obs_rms.count) == float(norm.obs_rms.count)
        for sample in (np.zeros((1,int(model.observation_space.shape[0])),np.float32), np.ones((1,int(model.observation_space.shape[0])),np.float32)):
            np.testing.assert_array_equal(model.predict(norm.normalize_obs(sample),deterministic=True)[0], loaded.predict(restored.normalize_obs(sample),deterministic=True)[0])
        restored.close()
        for rel, digest in state["source_hashes"].items(): assert sha(PACKAGE/rel) == digest
        state.update(status="training_complete", physical_steps=actual, macro_steps=actual,
                     model_sha256=final["model_sha256"], normalizer_sha256=final["normalizer_sha256"],
                     counters_verified=True, save_load_verified=True, completed_unix=time.time(),
                     evaluation_selection="fixed final budget; all seeds retained",
                     action_contract=cfg["action_contract"], pn_noise_permission=cfg["pn_noise_permission"],
                     formal_model=not cfg.get("smoke_only", False))
        metrics.close(); report()
        print(json.dumps(plain(state)), flush=True)
    except BaseException:
        state.update(status="failed", error=traceback.format_exc())
        try:
            if raw is not None: atomic(out / "failure_tails.json", raw.env_method("audit_tail"))
        except Exception: pass
        report(); raise
    finally:
        if norm is not None: norm.close()
        elif raw is not None: raw.close()


if __name__ == "__main__": main()
