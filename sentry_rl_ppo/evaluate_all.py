"""Held-out native games, matched HP probes and figures for one or more MaskablePPO runs."""
import argparse, csv, gc, json
from collections import Counter, defaultdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from sentry_rl_ppo.train_ppo import (ROOT, ORDER, FEATURE_NAMES, VALIDATION, MaskablePPO, SentryTrainingWrapper,
                                     evaluate, make_model, output_path, parallel_map)

POLICIES = ("masked_random", "untrained_step0", "heuristic", "best")
HP = (1., .5, .3, .15)
COLORS = ("#708198", "#B87420", "#008372", "#205BB0")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dirs", nargs="+", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, default=ROOT/"runs/evaluation")
    p.add_argument("--duration", type=int, default=180)
    p.add_argument("--first-test-seed", type=int, default=10001)
    p.add_argument("--test-episodes", type=int, default=24)
    p.add_argument("--n-workers", type=int, default=6)
    a = p.parse_args(argv)
    if min(a.test_episodes, a.duration, a.n_workers) < 1 or a.first_test_seed < 0:
        p.error("positive counts and nonnegative test seeds required")
    return a


def check_split(log, seeds):
    header, *rows = log
    cfg = header["config"]
    used = set(VALIDATION) | {cfg["seed"]}
    if all("training_seeds" in r for r in rows):
        used.update(s for r in rows for s in r["training_seeds"])
    else:  # Legacy logs: bound every worker's reset count by the total completed episodes.
        count = sum(r["episodes"] for r in rows)
        for rank in range(cfg["n_envs"]):
            start = cfg["seed"] + 1000 * rank
            used.update(s for s in seeds if start <= s <= start + count)
    if overlap := used.intersection(seeds):
        raise ValueError(f"test seeds overlap training or validation: {sorted(overlap)}")


def load_runs(paths, seeds):
    logs, models = {}, {("masked_random", ""): "masked_random", ("heuristic", ""): "heuristic"}
    for path in paths:
        path = path if path.exists() else ROOT/path
        log = json.loads((path/"training_log.json").read_text())
        model = MaskablePPO.load(path/"best.zip", device="cpu")
        if model.observation_space.shape != (len(FEATURE_NAMES),):
            raise ValueError(f"{path}: M3.6 requires a 51-feature model, got {model.observation_space.shape}. "
                             "Archived 45-feature checkpoints require the M3-A evaluator.")
        if tuple(log[0].get("feature_names", FEATURE_NAMES)) != FEATURE_NAMES:
            raise ValueError(f"{path}: observation feature order differs from M3.6")
        check_split(log, seeds)
        cfg = SimpleNamespace(**(log[0]["config"] | {"device": "cpu"}))
        if cfg.seed in logs:
            raise ValueError(f"duplicate training seed {cfg.seed}")
        logs[cfg.seed] = log
        with SentryTrainingWrapper(duration=cfg.duration) as env:
            models["untrained_step0", cfg.seed] = make_model(cfg, env).policy
        if model.seed != cfg.seed or model.observation_space != env.observation_space or model.action_space != env.action_space:
            raise ValueError(f"checkpoint/config mismatch in {path}")
        models["best", cfg.seed] = model.policy
    return logs, models


def game(models, duration, job):
    key, seed = job
    return evaluate(models[key], duration, seed, trace=True)


def detail(key, episode):
    actions = episode["actions"]
    count, n = Counter(actions), len(actions)
    counts = {k: count[k] for k in ORDER} | {"NO_COMMAND": count[None]}
    assert sum(counts.values()) == n and not count["M04"]
    return dict(policy=key[0], train_seed=key[1], test_seed=episode["seed"], steps=n,
                reward_v1=episode["v1"], shaped_reward=episode["shaped"], shots=episode["shots"],
                alive_ratio=episode["alive"]/n, end_alive_rate=int(episode["end_alive"]),
                recovery_count=count["R01"]+count["R02"], **counts,
                **{k+"_fraction": v/n for k, v in counts.items()})


def summarize(details):
    groups, totals, rows = defaultdict(list), {}, []
    metrics = list(details[0])[3:]
    for r in details:
        groups[r["policy"], r["train_seed"]].append([r[k] for k in metrics])

    def add(scope, policy, seed, data):
        values = np.asarray(data, dtype=float)
        means = values.mean(0)
        row = dict(scope=scope, policy=policy, train_seed=seed, n=len(data))
        row.update({k+"_mean": x for k, x in zip(metrics, means)})
        row.update({k+"_std": x for k, x in zip(metrics, values.std(0))})
        rows.append(row)
        totals[policy] = row
        return means

    for policy in POLICIES:
        means = [add("test_episodes", p, s, data) for (p, s), data in groups.items() if p == policy]
        if policy in ("best", "untrained_step0"):
            add("training_seeds", policy, "", means)
        t = totals[policy]
        print(f"{policy:16} v1={t['reward_v1_mean']:9.5f} shaped={t['shaped_reward_mean']:8.5f} "
              f"shots={t['shots_mean']:.2f} alive={t['alive_ratio_mean']:.2%} "
              f"end_alive={t['end_alive_rate_mean']:.2%} R01+R02={t['recovery_count_mean']:.2f}", flush=True)
    return rows, totals


@torch.no_grad()
def probe(models, frames):
    rows = []
    print("train_seed scenario source test_seed tick hp", *ORDER)
    for (policy, seed), net in models.items():
        if policy != "best":
            continue
        for full, label in ((True, "full"), (False, "nonfull")):
            if full not in frames:
                raise RuntimeError(f"no real {label} frame in test games")
            source, (test_seed, tick, base, legal, _) = frames[full]
            for hp in HP:
                obs, mask = base.copy(), legal.copy()
                obs[2] = hp
                if full:
                    mask[ORDER.index("R02")] = hp < 1.
                assert np.array_equal(np.delete(obs, 2), np.delete(base, 2)) and mask.any()
                dist = net.get_distribution(torch.from_numpy(obs[None]), action_masks=mask[None])
                p = dist.distribution.probs[0].numpy().astype(float)
                assert np.isclose(p.sum(), 1.) and not p[~mask].any()
                print(seed, label, source[0], test_seed, tick, f"{hp:.2f}", *(f"{x:.9g}" for x in p))
                rows.append(dict(train_seed=seed, scenario=label, source=source[0], source_train_seed=source[1],
                                 test_seed=test_seed, tick=tick, own_outpost=base[26], self_hp_ratio=hp,
                                 base_obs=json.dumps(base.tolist()), base_mask=json.dumps(legal.tolist()),
                                 action_mask=json.dumps(mask.tolist()), **dict(zip(ORDER, p))))
    return rows


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    a = parse_args(argv)
    seeds = range(a.first_test_seed, a.first_test_seed + a.test_episodes)
    logs, models = load_runs(a.run_dirs, seeds)
    out = output_path(a.output_dir)
    jobs = [(key, s) for s in seeds for key in models]
    print(f"held-out seeds={seeds[0]}..{seeds[-1]} duration={a.duration}s workers={a.n_workers} games={len(jobs)}", flush=True)
    gc.set_threshold(50000)
    games = parallel_map(partial(game, models, a.duration), jobs, a.n_workers, report=True)
    frames, details = {}, []
    for (key, seed), episode in zip(jobs, games, strict=True):
        assert episode["seed"] == seed
        details.append(detail(key, episode))
        for frame in episode["states"]:
            full = bool(frame[2][26] == 1.)
            if full not in frames or frame[3].sum() > frames[full][1][3].sum():
                frames[full] = key, frame
    summary, totals = summarize(details)
    probes = probe(models, frames)
    save_csv(out/"per_episode_details.csv", details)
    save_csv(out/"evaluation_summary.csv", summary)
    save_csv(out/"counterfactual_hp_probe.csv", probes)
    figures(out, logs, totals, probes, a.duration, len(seeds))


def band(ax, x, y, color, label=None, marker=None):
    mu, std = np.mean(y, axis=0), np.std(y, axis=0)
    ax.fill_between(x, mu-std, mu+std, color=color, alpha=.16, linewidth=0)
    ax.plot(x, mu, color=color, label=label, lw=2.2, marker=marker, ms=5)


def figures(out, logs, totals, probes, duration, n_tests):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, StrMethodFormatter
    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#B6C4D2",
             "axes.labelcolor": "#354760", "text.color": "#182B44", "axes.titleweight": "bold",
             "axes.titlepad": 12, "axes.axisbelow": True, "axes.grid": True, "axes.grid.axis": "y",
             "grid.color": "#E2E9EF", "xtick.color": "#47596E", "ytick.color": "#47596E",
             "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "font.size": 10}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
        variability = "1 training seed" if len(logs) == 1 else f"{len(logs)} training seeds   /   mean ± 1 SD"
        lengths = {log[0]["config"]["duration"] for log in logs.values()}
        if len(lengths) != 1:
            raise ValueError("validation rewards must use a common duration")
        phase = "validation" if any("eval_v1" in row for log in logs.values() for row in log) else "training"
        fig.suptitle(f"MaskablePPO    /    {lengths.pop()} s {phase}    /    {variability}", fontsize=14, weight="bold")
        for ax, metric, title, color in zip(axes, ("eval_v1", "explained_variance", "entropy"),
                ("Validation Reward V1.0", "Explained Variance", "Policy Entropy (nats)"), COLORS[1:][::-1]):
            series = []
            for header, *rows in logs.values():
                data = {r["steps"]: r[metric] for r in rows if r.get(metric) is not None}
                if metric == "eval_v1" and "untrained_step0" in header["baselines"]:
                    data[0] = header["baselines"]["untrained_step0"]["eval_v1"]
                series.append(data)
            x = sorted(set.intersection(*(set(s) for s in series)))
            if metric == "eval_v1" and not any(series):
                # The two-update smoke run ends before the first scheduled validation.
                ax.set(title="Training Reward V1.0", xlabel="Environment steps")
                for _, *rows in logs.values():
                    pairs = [(r["steps"], r["mean_ep_v1"]) for r in rows if r["mean_ep_v1"] is not None]
                    if pairs:
                        ax.plot(*zip(*pairs), "o-", color=color, label="Train only")
                ax.set_xlim(0, max(log[-1]["steps"] for log in logs.values()) * 1.05)
                continue
            if not x:
                raise ValueError(f"no matching steps for {metric}")
            band(ax, x, [[s[i] for i in x] for s in series], color, "PPO", "o" if metric == "eval_v1" else None)
            ax.set(title=title, xlabel="Environment steps")
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.locator_params(axis="x", nbins=5)
        for idx, name in ((0, "Random"), (2, "Heuristic")):
            if not all(POLICIES[idx] in log[0]["baselines"] for log in logs.values()):
                continue
            y = np.mean([log[0]["baselines"][POLICIES[idx]]["eval_v1"] for log in logs.values()])
            axes[0].axhline(y, color=COLORS[idx], ls="--", label=name)
        axes[0].legend(loc="upper left", fontsize=9)
        fig.savefig(out/"training_curves.png", dpi=165)
        plt.close(fig)

        fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.6), layout="constrained")
        fig.suptitle(f"Held-out games    /    {n_tests} test seeds × {duration} s    /    {variability}", fontsize=14, weight="bold")
        for ax, metric, title in zip(axes[:2], ("reward_v1_mean", "alive_ratio_mean"), ("Official Reward V1.0", "Alive Ratio")):
            vals = [totals[k][metric] for k in POLICIES]
            bars = ax.bar(["Random", "Step 0", "Rule", "Best"], vals, color=COLORS, width=.68)
            pct = metric == "alive_ratio_mean"
            ax.bar_label(bars, labels=[f"{v:.1%}" if pct else f"{v:.2f}" for v in vals], padding=4, fontsize=9)
            ax.axhline(0, color="#8394A9", lw=.8)
            ax.set_title(title)
            ax.margins(y=.18)
            if pct:
                ax.set_ylim(0, 1.14)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
        for ax, scene, title in zip(axes[2:], ("full", "nonfull"), ("Full control", "Contested or lost")):
            for code, name, color in zip("ADR", ("Attack", "Defense", "Recovery"), COLORS[1:]):
                matrix = [[sum(row[k] for k in ORDER if k.startswith(code)) for row in probes
                           if row["train_seed"] == seed and row["scenario"] == scene] for seed in logs]
                band(ax, HP, matrix, color, name, "o")
            ax.set(title=title, xlabel="Self HP ratio" + ("  ·  R02 enabled below 1" if scene == "full" else "  ·  fixed mask"),
                   xticks=HP, xlim=(1.05, .1), ylim=(-.04, 1.05))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(fontsize=8, loc="upper center", ncols=3, handlelength=1, columnspacing=.9)
        axes[2].set_ylabel("Masked action probability")
        fig.savefig(out/"evaluation_comparison.png", dpi=165)
        plt.close(fig)


if __name__ == "__main__":
    main()
