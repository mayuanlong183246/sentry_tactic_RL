"""Compare three policies on the same real, actionable validation frames."""
from collections import Counter
import gc, json
from types import SimpleNamespace
import numpy as np
import torch
from sentry_rl_ppo.train_ppo import (ROOT, ORDER, VALIDATION, MaskablePPO, SentryTrainingWrapper,
                                     evaluate_parallel, make_model, scores)

RUN = ROOT / "runs/m3a_180s_seed42"


@torch.no_grad()
def top4(model, obs, mask):
    dist = model.policy.get_distribution(torch.from_numpy(obs[None]), action_masks=mask[None])
    p = dist.distribution.probs[0].numpy()
    assert np.isclose(p.sum(), 1) and not p[~mask].any()
    return " ".join(f"{ORDER[i]}={p[i]:.8f}" for i in np.argsort(-p, kind="stable")[:4])


if __name__ == "__main__":
    gc.set_threshold(50000)
    header, *log = json.loads((RUN/"training_log.json").read_text())
    a = SimpleNamespace(**header["config"])
    assert log[-1]["steps"] == a.total_timesteps == 12288
    with SentryTrainingWrapper(duration=a.duration) as env:
        models = {"untrained_step0": make_model(a, env)}
    records = dict(header["baselines"])
    for key in ("shaped", "v1"):
        name = "best_"+key
        models[name] = MaskablePPO.load(RUN/(name+".zip"), device="cpu")
        records[name] = max((r for r in log if "validation" in r), key=lambda r: r["eval_"+key])
    frames = []
    for name, model in models.items():
        runs = evaluate_parallel(model, a.duration, VALIDATION, n_envs=a.n_envs, trace=True)
        for r in runs:
            frames.extend(r.pop("states"))
        # The M3 reward shaping differs from M3-A. Compare the physical trajectory and raw V1.
        def physical(rows):
            return [{k:v for k,v in r.items() if k not in ("states", "shaped")} for r in rows]
        assert physical(runs) == physical(records[name]["validation"])
        print(f"{name} step={records[name].get('steps', 0)} seeds={VALIDATION} physical_match=True "
              f"M3_shaped={scores(runs)['eval_shaped']:.6f}", flush=True)
    for label in "ABCD":
        for seed, tick, obs, mask, ammo in frames:
            hp, area = obs[2], obs[26]
            match = dict(A=tick<=105 and hp>.95 and ammo>=250, B=area!=1 and hp>=.45,
                         C=hp<.45 or ammo<50, D=area==1 and hp>.70 and tick>=300)
            if match[label] and mask.sum()>=4:
                print(f"{label} seed={seed} tick={tick} hp={hp:.4f} ammo={ammo} own_outpost={area:+.1f} legal={mask.sum()}")
                for name, model in models.items():
                    print(f"  {name:16} {top4(model, obs, mask)}")
                break
        else:
            raise RuntimeError(f"missing real scene {label}")
    print("policy steps", *ORDER, "NO_COMMAND shots/game alive_per_step alive_at_end archived_M3A_shaped eval_v1")
    for name, rec in records.items():
        runs = rec["validation"]
        counts = Counter(k for r in runs for k in r["actions"])
        n, s = counts.total(), scores(runs)
        print(name, n, *(counts[k] for k in (*ORDER, None)), f"{np.mean([r['shots'] for r in runs]):.3f}",
              f"{sum(r['alive'] for r in runs)/n:.2%} {np.mean([r['end_alive'] for r in runs]):.2%}",
              f"{s['eval_shaped']:.6f} {s['eval_v1']:.6f}")
