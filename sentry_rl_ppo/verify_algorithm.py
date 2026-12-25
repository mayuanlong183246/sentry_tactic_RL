"""Paired native-policy audit and a separate, deliberately simplified five-second PPO experiment."""
from time import perf_counter
START = perf_counter()
import argparse, gc, json, math, multiprocessing as mp, signal, subprocess, sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import gymnasium as gym
import numpy as np
import torch
from rmuc_arena import sdk
from sentry_rl import reward_v1
from sentry_rl.point_geometry import PointGeometry, convert_field_axes, in_zone
from sentry_rl_ppo.armed_backend import POINTS, STOCK
from sentry_rl_ppo.env_wrapper import SentryTrainingWrapper, shaped_terms
from sentry_rl_ppo.heuristic_policy import HeuristicSentryPolicy
from sentry_rl_ppo.train_ppo import ROOT, ORDER, BaseCallback, Logger, make_model, parse_args
from stable_baselines3.common.vec_env import DummyVecEnv

SEEDS = (2001, 2002, 2004, 2006)
LIMIT = 235
KINDS = ("camp_supply", "thrash_switch", "blind_rush", "tactical_v2")
TEST = range(10001, 10025)
G = PointGeometry()
RULES = sdk.RULES_2027
TARGET = {name: convert_field_axes(pt["red"]["x"], pt["red"]["y"], 28, 15)
          for name, pt in json.loads(POINTS.read_text())["points"].items() if "red" in pt}
REC = [ORDER.index(k) for k in ("R01", "R02", "D01")]
SPAWN = G.layout["spawn_points"]["red"]
RULE = HeuristicSentryPolicy()


def physical(job):
    kind, seed, deadline = job
    shaped = alive = switches = weak = clears = 0
    terms, counts = Counter(), Counter()
    with SentryTrainingWrapper(duration=180) as env:
        obs, _ = env.reset(seed=seed)
        assert Path(f"/proc/{env.battle.match.process.pid}/exe").samefile(STOCK)
        for i in range(36):
            if perf_counter() >= deadline:
                return kind, seed, i, None
            mask = env.action_masks()
            if kind != "tactical_v2":
                a = ORDER.index(dict(camp_supply="R01", thrash_switch=("M01", "M02")[i % 2], blind_rush="A01")[kind])
                if not mask[a]:
                    a = mask.argmax()
            else:
                a = RULE.predict(obs, mask)
            assert mask[a] and env.observation_space.contains(obs)
            was_weak = bool(obs[45])
            obs, r, done, trunc, info = env.step(int(a))
            weak += int(obs[45])
            clears += int(was_weak and env.me["alive"] and not obs[45])
            shaped += r
            terms.update(info["shaped_terms"])
            alive += int(env.me["alive"])
            counts[info["selected"]] += 1
            switches += info["components"]["unjustified_switch_penalty"] < 0
            assert not trunc
            if done:
                break
        assert done and i == 35 and shaped == info["episode_shaped_reward"]
    assert env.battle.reaped
    assert math.isclose(shaped, sum(terms.values()), abs_tol=1e-10)
    return kind, seed, i+1, (shaped, shaped-terms["r_v1"], info["episode_reward_v1"], alive/(i+1),
                             counts["R01"]+counts["R02"], switches, counts["R01"], counts["R02"],
                             terms["r_zone"], terms["r_recovery"], terms["r_combat"], terms["r_survival"], weak, clears)


def audit(results):
    columns = "shaped indiv v1 alive_ratio R01+R02 penalized_switches R01 R02 zone recovery combat survival weak_steps clears"
    width = min((len(scores) for _,_,_,scores in results if scores is not None), default=0)
    print("A policy seeds steps", *columns.split()[:width])
    means = {}
    for kind in KINDS:
        rows = {s:(n, scores) for k,s,n,scores in results if k == kind}
        if set(rows) != set(SEEDS) or any(r is None for n,r in rows.values()):
            print(kind, "incomplete", {s:n for s,(n,r) in rows.items()})
            continue
        means[kind] = np.mean([rows[s][1][:width] for s in SEEDS], axis=0)
        print(kind, len(rows), sum(n for n,_ in rows.values()), *(f"{v:.6f}" for v in means[kind]))
    camp, thrash, rush, tactical = (means.get(k) for k in KINDS)
    paired = rush is not None and tactical is not None
    return {"A1 camp_indiv<-1":camp[1] < -1 if camp is not None else None,
            "A2 thrash_indiv<0":thrash[1] < 0 if thrash is not None else None,
            "A3 tactical>blind_rush (shaped AND indiv)":np.all(tactical[:2] > rush[:2]) if paired else None,
            "A4 tactical_v1>blind_rush_v1":tactical[2] > rush[2] if paired else None}


def legal(hp, own):
    mask = np.ones(len(ORDER), bool)
    mask[ORDER.index("M04")] = False
    mask[ORDER.index("R02")] = own == 0 and hp < 400
    mask[ORDER.index("D04")] = own == 2
    return mask


class CalibratedTacticalEnv(gym.Env):
    """Straight-line movement and stochastic card pressure. No Arena physics or policy workers."""
    def __init__(self, *, training=False):
        self.training = training
        self.starts = Counter()
        with SentryTrainingWrapper(duration=180) as base:
            self.observation_space, self.action_space = base.observation_space, base.action_space
        self.v = [0.]*69
        self.session = SimpleNamespace(policy=lambda: SimpleNamespace(values=self.v), in_flight=lambda: self.pending)
        self.ref = dict(control=dict(red=0., blue=0.), events=[], outposts={t:dict(hp=1000.) for t in ("red","blue")})
        self.view = dict(team="red", arena=G.layout, enemies=[], referee=self.ref)
        self.session._view = SimpleNamespace(data=self.view, team="red", frame=SimpleNamespace(tick=0))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = self.wait = self.elapsed = self.grants = self.protected = 0
        self.wave = self.respawn = 0
        self.pending = self.previous = None
        self.cover = (False, False)
        self.ref["positions"] = {t+"_outpost":dict(controller=t, control="full", progress=0.)
                                 for t in ("red", "blue")}
        self.ref["control"].update(red=0., blue=0.)
        self.me = dict(team="red", slot=7, x=SPAWN["7"][0], y=SPAWN["7"][1], hp=400, max_hp=400,
                       heat=0, max_heat=200, alive=True, ammo=300, weak=False, invulnerable=False)
        self.noise = self.np_random.random((36, 6))  # paired draws, even across different death times
        # Only training gets randomized starts. Keep the evaluation noise stream unchanged.
        draw = self.np_random.random() if self.training else 1.
        if draw < .45:
            self.ref["positions"]["red_outpost"].update(controller="blue", control="full")
            self.previous = "A01"
            self.me["x"], self.me["y"] = TARGET["A01"]
            self.wave = 3
            if draw >= .25:
                self.me.update(hp=40, weak=True, invulnerable=True)
                self.protected, self.wave = 6, 2
        self.starts[self.wave] += 1
        return self.observe(0), {}

    def observe(self, gain):
        self.q = tuple(2 if p["controller"] == "blue" else int(p["control"] != "full")
                       for p in self.ref["positions"].values())
        self.v[23:30] = [180-5*self.t, 0, 0, 10000, 1000, 10000, 1000]
        self.v[32:36], self.v[42], self.v[63] = (0, 2, *self.q), gain, self.elapsed
        self.view["robots"] = [self.me]
        for i, pt in ((1, SPAWN["1"]), (3, TARGET["D02"] if self.cover[0] else SPAWN["3"]),
                      (4, TARGET["A02"] if self.cover[1] else SPAWN["4"])):
            self.view["robots"].append(dict(team="red", slot=i, x=pt[0], y=pt[1], hp=400,
                                            max_hp=400, alive=True, weak=False))
        self.session._view.frame.tick = self.t  # abstract ledger index, not a 50 ms physical tick
        return SentryTrainingWrapper._features(self)

    def action_masks(self):
        if self.wait:
            return np.array([a == self.previous for a in ORDER])
        return legal(self.me["hp"], self.q[0])

    def cards(self, on, travel, hostile):
        # Quantize season2027::update_positions to seconds. Opposed contacts freeze the clock.
        positions = self.ref["positions"]
        for sec in range(1, 6):
            for (key, p), ally, blue in zip(positions.items(), self.cover, hostile):
                fortress = key == "red_outpost" and "red_fortress" in on and p["controller"] == "blue"
                red = ally or (sec > travel and (key in on or key.replace("outpost", "central") in on or fortress))
                held, other = (red, blue) if p["controller"] == "red" else (blue, red)
                full = p["control"] == "full"
                if held and other:
                    continue
                advance = not held and (other or not full)
                p["progress"] = max(0., p["progress"] + (1 if advance else -1))
                if p["progress"] >= RULES["control"]["capture_s"]:
                    p.update(controller="blue" if p["controller"]=="red" else "red",
                             control="temporary" if full else "full", progress=0.)
            owners = {p["controller"] for p in positions.values()}
            if len(owners) == 1:
                self.ref["control"][owners.pop()] += RULES["control"]["outpost_pair_rate_per_s"]

    def step(self, action):
        assert self.t < 36 and self.action_masks()[action]
        prev, m = self.me, self.me.copy()
        before = reward_v1.capture(self.session._view)
        prev_area = self.ref["positions"]["red_outpost"].copy()
        name = ORDER[action] if not self.wait else None
        switch = int(bool(name and self.pending and self.pending != name))
        red, blue, raid, guard, damage, rounds = self.noise[self.t]
        self.t += 1
        shots, on, travel = 0, set(), 0.
        if self.wait:
            self.wait -= 1
            if not self.wait:
                self.respawn = self.t
                self.protected = self.t + 6  # normal revive, shield up to 30 s
                m.update(alive=True, hp=40, weak=True, invulnerable=True)
        else:
            start, goal = (m["x"],m["y"]), TARGET[name]
            distance = math.dist(start, goal)
            travel = 5*distance/10.5
            f = min(1., 10.5/max(distance,1e-9))
            m["x"],m["y"] = pt = tuple(x+f*(y-x) for x,y in zip(start,goal))
            self.elapsed = self.elapsed+5 if self.pending == name else 5
            self.previous, self.pending = name, name if f < 1 else None
            on = {k for k,z in G.zones.items() if in_zone(pt,z)}
            supply = "red_supply" in on
            outpost = any(t+"_outpost" in on and q==0 for t,q in zip(("red","blue"), self.q))
            if m["weak"] and (supply or outpost):
                m["weak"] = False
                self.protected = min(self.protected, max(self.t, self.respawn+2))
            if m["x"] >= 9.0:
                shots = 0 if m["weak"] else min(m["ammo"], 18+int(19*rounds))
                if m["x"] >= 13.5:
                    exposed = (self.q[0] > 0 and not self.cover[0]) or self.q[1] > 0
                    loss = 45 + int(85*damage) if exposed else 22 + int(45*damage)
                else:
                    loss = int(24*damage)
                if m["invulnerable"]:
                    loss = 0
                m.update(hp=max(0, m["hp"]-loss), ammo=m["ammo"]-shots)
            m["invulnerable"] = self.t < self.protected
            if not m["hp"]:
                m["alive"], self.wait, self.pending, on = False, 3, None, set()
            elif not m["weak"] and (supply or outpost):
                heal = RULES["heal"]
                rate = heal["supply_ratio_per_s"] * (1 if supply else heal["outpost_ratio_of_supply"])
                m["hp"] = min(400, m["hp"]+round(rate*400*5*max(0,1-distance/10.5)))
                grant = RULES["sentry"]["supply_grant"]
                due = 5*self.t//grant["interval_s"] if supply else self.grants
                m["ammo"] += (due-self.grants)*grant["amount"] + (100 if supply and m["ammo"] < 40 else 0)
                self.grants = due
        self.cover = red < .25, raid < .12
        active_on = set() if not m["alive"] or m["weak"] else on
        home_defended = self.cover[0] or bool({"red_outpost", "red_central", "red_fortress"} & active_on)
        if home_defended:
            self.wave = max(0, self.wave - 2)
            blue_home = False
        else:
            if self.wave == 0 and blue < .32:
                self.wave = 4
            elif self.wave > 0:
                self.wave -= 1
            blue_home = self.wave > 0 or (self.q[0] == 2 and blue < .70)
        self.cards(active_on, travel, (blue_home, guard < .58))
        self.me = m
        obs = self.observe(m["hp"]-prev["hp"])
        key = str(self.t)
        v1 = reward_v1.settle([before,reward_v1.capture(self.session._view)], key, dict(decision_id=key,count=switch))
        assert not v1["errors"], v1["errors"]
        terms = shaped_terms(prev, m, self.view, shots, name, v1["value"], v1["components"], prev_area)
        return obs, sum(terms.values()), self.t==36, False, dict(shaped_terms=terms, selected=name, shots=shots)


class Updates(BaseCallback):
    def __init__(self):
        super().__init__()
        self.ev = []

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps:
            log = self.logger.name_to_value
            self.ev.append(float(log["train/explained_variance"]))
            if len(self.ev) % 8 == 0 or len(self.ev) >= 60:
                print(f"B update={len(self.ev):02} steps={self.num_timesteps:5} lr={log['train/learning_rate']:.8f} "
                      f"EV={self.ev[-1]:.6f} value_loss={log['train/value_loss']:.6f}", flush=True)

    _on_training_end = _on_rollout_start


def test_returns(model):
    results = []
    for name in ("masked_random", "blind_rush", "trained"):
        envs = [CalibratedTacticalEnv(training=False) for _ in TEST]
        obs = np.stack([e.reset(seed=s)[0] for e,s in zip(envs, TEST)])
        assert all(e.t == e.wave == 0 and e.previous is None and e.me["hp"] == 400
                   and e.me["ammo"] == 300 and not e.me["weak"] and e.q == (0, 2) for e in envs)
        rng = [np.random.default_rng(90000+s) for s in TEST]
        totals = np.zeros(len(TEST))
        for i in range(36):
            masks = np.stack([e.action_masks() for e in envs])
            if name == "trained":
                actions = model.predict(obs, deterministic=True, action_masks=masks)[0]
            elif name == "masked_random":
                actions = [g.choice(np.flatnonzero(m)) for g,m in zip(rng,masks)]
            else:
                rush = ORDER.index("A01")
                actions = [rush if m[rush] else m.argmax() for m in masks]
            for j,(env,a) in enumerate(zip(envs,actions,strict=True)):
                obs[j],r,done,trunc,_ = env.step(int(a))
                assert done == (i==35) and not trunc
                totals[j] += r
        for e in envs:
            e.close()
        print(f"B test {name:16} mean={totals.mean():.6f} std={totals.std():.6f}")
        results.append(totals)
    checks = {}
    for i, (name, scores) in enumerate(zip(("masked_random","blind_rush"), results[:2]), 2):
        delta = results[-1] - scores
        n, wins = np.count_nonzero(delta), np.count_nonzero(delta>0)
        p = sum(math.comb(n,k) for k in range(wins,n+1))/2**n
        print(f"B paired vs {name} delta={delta.mean():+.6f} wins={wins}/{n} sign_test_p={p:.6g}")
        checks[f"B{i} trained>{name} p<0.05"] = delta.mean()>0 and p < .05
    return checks


@torch.no_grad()
def probe(model):
    with CalibratedTacticalEnv(training=False) as env:
        base = env.reset(seed=TEST.start)[0]
        for _ in range(4):
            base, _, done, trunc, _ = env.step(ORDER.index("A01"))
            assert not done and not trunc
        print(f"B probe seed={TEST.start} A01_steps={env.t} hp={base[2]:.4f} "
              f"cover={base[49]:g}->0 enemy={base[27]:g}->-1")
        base[49], base[27] = 0., -1.
    # Use one preselected reference and report marginal changes as well as the joint revival.
    states = ((1.,0.), (.15,0.), (1.,1.), (.10,0.), (.10,1.))
    top, changes = [], []
    for q, label in ((0,"full"), (2,"lost")):
        x = np.tile(base, (len(states),1))
        x[:,26] = 1. if q == 0 else -1.
        x[:,[2,45]] = states
        rest = np.delete(x, [2,26,45], axis=1)
        assert np.all(rest == np.delete(base, [2,26,45]))
        masks = np.stack([legal(hp*400,q) for hp,_ in states])
        if q == 2:
            assert (masks == masks[0]).all() and not masks[:,REC[1]].any()
        def probabilities(mask):
            p = model.policy.get_distribution(torch.from_numpy(x),action_masks=mask).distribution.probs.numpy()
            assert np.allclose(p.sum(1),1) and not p[~mask].any()
            return p
        p = probabilities(masks)
        total = p[:,REC].sum(1)
        fixed = probabilities(np.repeat(masks[:1],len(states),axis=0))[:,REC].sum(1)
        top.append(ORDER[p[0].argmax()])
        for (hp,w), row, prob, same in zip(states,p,total,fixed):
            print(f"B own={label} hp={hp:.2f} weak={w:.0f} top={ORDER[row.argmax()]} p={row.max():.6f} "
                  f"R01={row[REC[0]]:.6f} R02={row[REC[1]]:.6f} D01={row[REC[2]]:.6f} "
                  f"restore={prob:.6f} fixed_restore={same:.6f}")
        if q == 0:
            changes = total[1:3]-total[0]
            print(f"B full restore_delta hp15={changes[0]:+.6f} weak_only={changes[1]:+.6f} "
                  f"fixed_hp15={fixed[1]-fixed[0]:+.6f}")
        else:
            delta = p[:,REC[0]]-p[0,REC[0]]
            print(f"B lost fixed_mask=True R02=False R01_delta hp10={delta[3]:+.6f} "
                  f"weak_only={delta[2]:+.6f} hp10_and_weak={delta[4]:+.6f}")
    return {"B4 healthy full_attack/lost_defense":top[0].startswith("A") and top[1].startswith("D"),
            "B5 full_restore_delta>=0.25 (hp15 OR weak)":max(changes)>=.25,
            "B6 lost_fixed_mask_R01_delta>=0.25":delta[4]>=.25}


def proxy():
    start = perf_counter()
    with TemporaryDirectory(dir=ROOT) as folder:
        a = parse_args(["--output-dir", folder, "--n-envs","8", "--n-steps","48", "--total-timesteps","24576",
                        "--batch-size","128", "--lr","0.0003", "--lr-end","0.0001", "--ent-coef","0.015",
                        "--gamma","0.98", "--seed","42"])
        vec = DummyVecEnv([lambda: CalibratedTacticalEnv(training=True) for _ in range(8)])
        try:
            cb = Updates()
            model = make_model(a,vec)
            model.set_logger(Logger(folder, []))
            model.learn(total_timesteps=a.total_timesteps, callback=cb, log_interval=None)
            assert model.num_timesteps==24576 and len(cb.ev)==64
            starts = sum((env.starts for env in vec.envs), Counter())
            print(f"B training starts standard={starts[0]} lost={starts[3]} lost_weak={starts[2]}")
            model.save(ROOT/folder/"proxy.zip")
            last, tail = cb.ev[-1], np.mean(cb.ev[-5:])
            print(f"B EV_last={last:.6f} EV_last5={tail:.6f} seeds={TEST.start}..{TEST.stop-1}")
            checks = {"B1 EV_last5>0.35":tail>.35}
            checks.update(test_returns(model))
            checks.update(probe(model))
        finally:
            vec.close()
    print(f"B elapsed_s={perf_counter()-start:.3f}", flush=True)
    return checks


def stage(jobs, start, limit, *, smoke=None):
    # Both stages use fresh native games. Only the per-game scalars cross the boundary.
    def timeout(*_):
        raise TimeoutError("verification time limit reached")
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(.01, limit-(perf_counter()-start)))
    results, checks = [], {}
    with mp.get_context("fork").Pool(8) as pool:
        pending = pool.imap_unordered(physical, [(kind,seed,start+limit-4) for kind,seed in jobs])
        proc = subprocess.Popen(smoke) if smoke else None
        try:
            if not proc:
                print("B proxy only features=51 seed=42 steps=24576 envs=8 rollout=48 batch=128 epochs=10 gamma=0.98 ent_coef=0.015")
                checks = proxy()
            for row in pending:
                results.append(row)
                metrics = "incomplete" if row[3] is None else "shaped=%.9f indiv=%.9f v1=%.9f" % tuple(row[3][:3])
                print(f"A {row[0]} seed={row[1]} steps={row[2]} {metrics} elapsed_s={perf_counter()-start:.2f}", flush=True)
            if proc and proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, smoke)
        finally:
            if proc and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=1)
    signal.setitimer(signal.ITIMER_REAL, 0)
    assert not mp.active_children() and not any(p.read_text().strip() for p in Path("/proc/self/task").glob("*/children"))
    print(f"stage elapsed_s={perf_counter()-start:.3f} children=0", flush=True)
    return results, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-smoke", action="store_true",
                        help="Two bounded local stages: smoke plus first native games, then remaining games plus PPO")
    parser.add_argument("--resume-96", type=Path, help="Use this completed smoke run for the split evaluation")
    args = parser.parse_args()
    split = args.split_smoke
    if args.resume_96 and not split:
        parser.error("--resume-96 requires --split-smoke")
    gc.freeze()
    gc.set_threshold(50000)
    sdk_file = Path(sdk.__file__).resolve()
    assert sdk_file.samefile(ROOT.parent/"rmuc_arena/sdk.py")
    for path in (STOCK, sdk_file):
        print(f"stock {path} sha256={sha256(path.read_bytes()).hexdigest()}")
    jobs = [(k,s) for s in SEEDS for k in ("tactical_v2", "thrash_switch", "blind_rush", "camp_supply")]
    print(f"A duration=180 seeds={SEEDS} workers=8 games=16")
    first, start = [], START
    if split:
        smoke = [sys.executable, "-u", str(ROOT/"smoke_m3.py"), "--eval-duration", "30"]
        count = 4
        if args.resume_96:
            smoke.extend(["--resume-96", str(args.resume_96)])
            count = 7
        print(f"stage 1/2 smoke_m3.py + {count} native games limit_s=176", flush=True)
        first, _ = stage(jobs[-count:], START, 176, smoke=smoke)
        first = [r for r in first if r[3] is not None]
        jobs = [job for job in jobs if job not in {r[:2] for r in first}]
        start = perf_counter()
        print(f"stage 2/2 verify_algorithm.py {len(jobs)} native games + B limit_s=176", flush=True)
    results, checks = stage(jobs, start, 176 if split else LIMIT)
    results.extend(first)
    assert len(results) == len({(k,s) for k,s,_,_ in results}) == 16
    checks.update(audit(results))
    assert len(checks) == 10 and not mp.active_children()
    for key, passed in sorted(checks.items()):
        print("INCOMPLETE" if passed is None else "PASS" if passed else "FAIL", key)
    failed = [k for k,v in checks.items() if not v]
    print(f"elapsed_s={perf_counter()-START:.3f} children=0 passed={10-len(failed)}/10 failures={len(failed)}", flush=True)
    if failed:
        raise AssertionError(", ".join(failed))


if __name__ == "__main__":
    main()
