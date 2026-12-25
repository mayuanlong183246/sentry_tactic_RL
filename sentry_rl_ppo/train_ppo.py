"""Train SB3-Contrib MaskablePPO on the native decision environment."""
import argparse, gc, json, multiprocessing as mp, os, shutil, sys, tarfile
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
import torch
from sentry_rl_ppo.armed_backend import ROOT
from sentry_rl_ppo.env_wrapper import FEATURE_NAMES, ORDER, SentryTrainingWrapper
from sentry_rl_ppo.heuristic_policy import HeuristicSentryPolicy

torch.set_num_threads(1)
torch.multiprocessing.set_sharing_strategy("file_system")
if not find_spec("sb3_contrib") and (ROOT / ".cache/m2-deps.tar.gz").is_file():
    # Local uv packages for a read-only project venv. Unpack once, before forking.
    (ROOT / ".cache").mkdir(exist_ok=True)
    _deps = TemporaryDirectory(dir=ROOT / ".cache")
    with tarfile.open(ROOT / ".cache/m2-deps.tar.gz") as packages:
        packages.extractall(_deps.name, filter="data")
    sys.path.insert(0, _deps.name)
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import Logger
from stable_baselines3.common.vec_env import SubprocVecEnv

VALIDATION = (2001, 2002, 2003, 2004, 2005, 2006)
RESERVED = (*VALIDATION, *range(10001, 10501))
M3A = ROOT / "runs/m3a_180s_seed42"


def output_path(path):
    path = Path(path)
    path = (ROOT/path if path.parts[:1] == ("runs",) else path).resolve()
    if not path.is_relative_to(ROOT) or path.is_relative_to(M3A):
        raise ValueError("output must be inside sentry_rl_ppo and outside the protected M3-A run")
    path.mkdir(parents=True, exist_ok=True)
    return path


def auto_envs():
    cores = os.cpu_count() or 4
    if hasattr(os, "sched_getaffinity"):
        cores = min(cores, len(os.sched_getaffinity(0)))
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.is_file():
        limit, period = quota.read_text().split()
        if limit != "max":
            cores = min(cores, int(limit) // int(period))
    return max(2, min(16, (cores // 2) & ~1))


def formal_rollout(n_envs, duration=420):
    """Use a full 84-decision horizon for seven-minute games and keep shorter presets."""
    if duration >= 420:
        steps = 84
        limit = min(128, max(2, n_envs * steps // 2))
    elif n_envs <= 8:
        return 64, 128 if n_envs * 64 % 128 == 0 else 64
    else:
        steps, limit = (48, 96) if n_envs <= 12 else (32, 128)
    batch = next(b for b in range(limit, 1, -1) if n_envs * steps % b == 0)
    return steps, batch


def evaluate(model, duration, seed, trace=False):
    rng, rule = np.random.default_rng(seed), HeuristicSentryPolicy()
    with SentryTrainingWrapper(duration=duration) as env:
        obs, info = env.reset(seed=seed)
        actions, states, alive, end, trunc = [], [], 0, False, False
        while not (end or trunc):
            mask = env.action_masks()
            if trace and env.env.action_masks().any():
                states.append((seed, info["tick"], obs, mask, env.me["ammo"]))
            if model == "masked_random":
                action = rng.choice(np.flatnonzero(mask))
            elif model == "heuristic":
                action = rule.predict(obs, mask)
            else:
                action, _ = model.predict(obs, deterministic=True, action_masks=mask)
            assert mask[int(action)]
            obs, _, end, trunc, info = env.step(int(action))
            actions.append(info["selected"])
            alive += int(env.me["alive"])
    assert end and not trunc and env.battle.reaped
    return dict(seed=seed, v1=info["episode_reward_v1"], shaped=info["episode_shaped_reward"], actions=actions,
                shots=env.battle.shots, alive=alive, end_alive=env.me["alive"], states=states)


def _init_eval(fn):
    global _episode  # Only in pool workers. The policy stays in forked memory, off the task queue.
    _episode = fn


def _run(seed):
    return _episode(seed)


def parallel_map(fn, jobs, workers, *, report=False):
    start = perf_counter()
    with mp.get_context("fork").Pool(min(len(jobs), max(1, workers)), _init_eval, (fn,)) as pool:
        results = []
        for i, result in enumerate(pool.imap(_run, jobs), 1):
            results.append(result)
            if report and (i % workers == 0 or i == len(jobs)):
                print(f"evaluation {i}/{len(jobs)} elapsed_s={perf_counter()-start:.2f}", flush=True)
        return results


def evaluate_parallel(policy_or_path, duration, seeds, n_workers=None, *, n_envs=None, trace=False):
    model = policy_or_path
    if isinstance(model, (str, Path)) and model not in ("masked_random", "heuristic"):
        model = MaskablePPO.load(model, device="cpu")
    fn = partial(evaluate, getattr(model, "policy", model), duration, trace=trace)
    if n_workers is None:
        n_workers = n_envs or getattr(model, "n_envs", None) or auto_envs()
    return parallel_map(fn, seeds, n_workers)


def scores(rows):
    return {"eval_"+k: float(np.mean([r[k] for r in rows])) for k in ("shaped", "v1")}


class Progress(BaseCallback):
    def __init__(self, args):
        super().__init__()
        self.args, self.history, self.best = args, [], {}
        self.header = [dict(steps=0, config=vars(args) | {"output_dir": str(args.output_dir)},
                            feature_names=FEATURE_NAMES, baselines={})]
        self.episodes, self.sample_s, self.start = [], 0., perf_counter()

    def write(self):
        path = self.args.output_dir / "training_log.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.header+self.history, allow_nan=False, indent=2))
        tmp.replace(path)

    def baselines(self, model):
        a, results = self.args, self.header[0]["baselines"]
        for name in ("masked_random", "untrained_step0", "heuristic"):
            runs = evaluate_parallel(model if name == "untrained_step0" else name, a.duration, VALIDATION, n_envs=a.n_envs)
            results[name] = dict(validation=runs, **scores(runs))
            self.write()
            print("step=0", name, scores(runs), "elapsed_s", round(perf_counter()-self.start, 2), flush=True)

    def _on_step(self):
        masks, actions = self.locals["action_masks"], self.locals["actions"].flatten()
        assert masks[np.arange(len(actions)), actions].all()
        self.seeds.update(i["episode_seed"] for i in self.locals["infos"])
        self.episodes.extend(i for i in self.locals["infos"] if "episode_reward_v1" in i)
        return True

    def _on_rollout_start(self):
        if self.num_timesteps:
            self.record_update()
        self.episodes.clear()
        self.seeds = set()
        self.started = perf_counter()

    def _on_rollout_end(self):
        self.sample_s += perf_counter() - self.started
        actions = self.model.rollout_buffer.actions.astype(int).ravel()
        counts = np.bincount(actions, minlength=len(ORDER))
        self.distribution = dict(zip(ORDER, (counts / len(actions)).tolist()))

    def _on_training_end(self):
        self.record_update()

    def record_update(self):
        # SB3 runs train() after on_rollout_end. Read its diagnostics before the next sample.
        log, a = self.logger.name_to_value, self.args
        mean = lambda k: float(np.mean([i[k] for i in self.episodes])) if self.episodes else None
        row = dict(steps=self.num_timesteps, elapsed_s=perf_counter()-self.start, fps=self.num_timesteps/self.sample_s,
                   learning_rate=float(log["train/learning_rate"]), training_seeds=sorted(self.seeds),
                   policy_loss=float(log["train/policy_gradient_loss"]), entropy=-float(log["train/entropy_loss"]),
                   mean_ep_shaped=mean("episode_shaped_reward"), mean_ep_v1=mean("episode_reward_v1"),
                   episodes=len(self.episodes), action_counts=self.distribution)
        for k in ("value_loss", "approx_kl", "clip_fraction", "explained_variance"):
            x = float(log["train/"+k])
            row[k] = x if np.isfinite(x) else None
        self.history.append(row)
        is_last = self.num_timesteps >= a.total_timesteps and len(self.history) >= a.eval_every_rollouts
        if len(self.history) % a.eval_every_rollouts == 0 or is_last:
            row["validation"] = evaluate_parallel(self.model, a.duration, VALIDATION, n_envs=a.n_envs)
            row.update(scores(row["validation"]))
            for k in ("shaped", "v1"):
                if row["eval_"+k] > self.best.get(k, -np.inf):
                    self.best[k] = row["eval_"+k]
                    path = a.output_dir / f"best_{k}.zip"
                    self.model.save(path)
                    if k == "shaped":
                        shutil.copyfile(path, a.output_dir / "best.zip")
        elif not self.best and self.num_timesteps >= a.total_timesteps:
            row["best_source"] = "final_before_first_validation"
            self.model.save(a.output_dir / "best.zip")
        row["elapsed_s"] = perf_counter()-self.start
        self.write()
        print(json.dumps({k:v for k,v in row.items() if k!="validation"}, allow_nan=False), flush=True)


def make_model(a, env):
    end = getattr(a, "lr_end", a.lr)  # M3-A used a constant rate.
    rate = a.lr if end == a.lr else lambda progress_remaining: end + (a.lr - end) * progress_remaining
    return MaskablePPO("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
                       n_steps=a.n_steps, batch_size=a.batch_size, n_epochs=a.n_epochs, learning_rate=rate,
                       gamma=a.gamma, gae_lambda=a.gae_lambda, ent_coef=a.ent_coef, device=a.device, seed=a.seed)


def train(a, *, baselines=True):
    gc.set_threshold(50000)
    a.output_dir = output_path(a.output_dir)
    cb = Progress(a)
    factory = partial(SentryTrainingWrapper, duration=a.duration, excluded_seeds=RESERVED)
    vec = SubprocVecEnv([factory]*a.n_envs, start_method="fork")
    try:
        model = make_model(a, vec)
        model.save(a.output_dir / "untrained_step0.zip")
        model.set_logger(Logger(str(a.output_dir), []))
        vec._seeds = [a.seed+1000*i for i in range(a.n_envs)]  # override SB3's seed+i before first reset
        initial = model.policy.action_net.weight.detach().clone()
        if baselines:
            cb.baselines(model)
        model.learn(total_timesteps=a.total_timesteps, callback=cb, log_interval=None)
        model.save(a.output_dir / "final.zip")
        return cb.history, (model.policy.action_net.weight.detach()-initial).norm().item()
    finally:
        vec.close()
        assert all(p.exitcode == 0 for p in vec.processes)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in dict(duration=180, n_envs=6, n_steps=64, batch_size=128, n_epochs=10, lr=3e-4,
                             lr_end=1e-4, gamma=.98, gae_lambda=.95, ent_coef=.015, device="cpu", seed=42,
                             total_timesteps=30720, eval_every_rollouts=4).items():
        parser.add_argument("--"+key.replace("_", "-"), type=type(default), default=default)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/exp")
    parser.add_argument("--no-baselines", action="store_true")
    a = parser.parse_args(argv)
    if a.n_envs < 0:
        parser.error("--n-envs must be nonnegative")
    a.n_envs = a.n_envs or auto_envs()
    return a


if __name__ == "__main__":
    a = parse_args()
    train(a, baselines=not a.no_baselines)
