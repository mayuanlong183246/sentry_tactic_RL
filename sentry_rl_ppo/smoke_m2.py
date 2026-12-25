"""Native M2 smoke test. The heuristic episode runs alongside training."""
from time import perf_counter
START = perf_counter()
from collections import Counter
import gc, json, multiprocessing as mp, os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sentry_rl_ppo.env_wrapper import FEATURE_NAMES, SentryTrainingWrapper
from sentry_rl_ppo.heuristic_policy import HeuristicSentryPolicy
from sentry_rl_ppo.train_ppo import ROOT, MaskablePPO, evaluate, parse_args, train

def heuristic():
    if cpus := os.getenv("M2_PROBE_CPUS"):
        os.sched_setaffinity(0, map(int, cpus.split(",")))
    policy, terms = HeuristicSentryPolicy(), Counter()
    with SentryTrainingWrapper(duration=60) as env:
        obs, _ = env.reset(seed=42)
        samples, v1, shaped = [obs], 0., 0.
        for i in range(12):
            mask = env.action_masks()
            assert mask.shape == (12,) and mask.dtype == np.bool_
            action = policy.predict(obs, mask)
            assert mask[action]
            obs, reward, end, trunc, info = env.step(action)
            samples.append(obs)
            assert end == (i == 11) and not trunc
            v1 += info["reward_v1"]
            shaped += reward
            terms.update(info["shaped_terms"])
        assert all(env.observation_space.contains(x) and np.isfinite(x).all() for x in samples)
        assert v1 == info["episode_reward_v1"] and shaped == info["episode_shaped_reward"]
        assert np.isclose(shaped, sum(terms.values())) and "attack" in env.battle.postures
        print("heuristic seed=42 steps=12 red-7 postures=", sorted(env.battle.postures), "shots=", env.battle.shots)
        print("features (min, max) over reset + 12 steps, finite and within [-5, 5]")
        for i, (name, col) in enumerate(zip(FEATURE_NAMES, np.array(samples).T, strict=True)):
            print(f"{i:02} {name} ({col.min():.6f}, {col.max():.6f})")
        print(f"reward_v1={v1:.6f} shaped_reward={shaped:.6f}", {k: round(v, 6) for k, v in terms.items()}, flush=True)
    assert env.battle.reaped


if __name__ == "__main__":
    gc.freeze()  # Keep the imported libraries on shared pages across fork.
    gc.set_threshold(50000)  # Avoid collecting short-lived JSON objects in the middle of a tick.
    print("MaskablePPO seed=42 n_envs=6 duration=60 n_steps=16 batch_size=48 n_epochs=10 total_timesteps=192", flush=True)
    with TemporaryDirectory(dir=ROOT) as d:
        args = parse_args(["--output-dir", d, "--duration", "60", "--n-envs", "6", "--n-steps", "16",
                           "--batch-size", "48", "--total-timesteps", "192"])
        probe = mp.get_context("fork").Process(target=heuristic)
        probe.start()
        try:
            rows, delta = train(args, baselines=False)
        finally:
            probe.join()
        assert probe.exitcode == 0 and np.isfinite(delta) and delta > 0
        assert json.loads((Path(d)/"training_log.json").read_text())[1:] == rows and (Path(d)/"best.zip").is_file()
        assert [r["steps"] for r in rows] == [96, 192]
        for row in rows:
            assert np.isclose(sum(row["action_counts"].values()), 1) and not row["action_counts"]["M04"]
            assert all(np.isfinite(row[k]) for k in ("policy_loss", "value_loss", "entropy", "approx_kl"))
        print(f"updates=2 masked_samples=192 episodes={sum(r['episodes'] for r in rows)} actor_head_delta_L2={delta:.8f}", flush=True)
        result = evaluate(MaskablePPO.load(Path(d)/"final.zip", device="cpu"), 60, 2001)
        assert len(result["actions"]) == 12
        print("final.zip deterministic masked 12/12", result)
    assert not mp.active_children() and not any(p.read_text().strip() for p in Path("/proc/self/task").glob("*/children"))
    print(f"reaped=True children=0 errors=0 elapsed_s={perf_counter()-START:.3f}")
