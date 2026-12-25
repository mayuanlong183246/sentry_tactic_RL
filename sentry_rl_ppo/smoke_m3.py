"""M3.6 native smoke. Train, reload and test a fresh 51-feature checkpoint."""
from time import perf_counter
START = perf_counter()
import argparse, csv, gc, json, multiprocessing as mp, os, signal
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from rmuc_arena.engine import arena_map
from sentry_rl_ppo import evaluate_all
from sentry_rl_ppo.env_wrapper import FEATURE_NAMES, SentryTrainingWrapper, shaped_terms
from sentry_rl_ppo.heuristic_policy import HeuristicSentryPolicy
from sentry_rl_ppo.train_ppo import ORDER, ROOT, MaskablePPO, auto_envs, parse_args, train

OUT = ROOT/"runs/m36_eval_smoke"


def rewards():
    from sentry_rl_ppo.verify_algorithm import CalibratedTacticalEnv, TARGET, legal
    assert len(FEATURE_NAMES) == 51 and FEATURE_NAMES[2] == "self_hp_ratio" and FEATURE_NAMES[26] == "own_outpost"
    arena = arena_map("rmuc2027")
    positions = {k+"_outpost": dict(controller=None, control="none") for k in ("red", "blue")}
    home = positions["red_outpost"]
    home.update(controller="red", control="full")
    view = dict(team="red", arena=arena, robots=[], referee=dict(positions=positions))
    c = dict(own_outpost_transition=0, enemy_outpost_transition=0, unjustified_switch_penalty=0)
    low = dict(alive=True, hp=100, max_hp=400, ammo=150, x=17., y=10.)
    def terms(prev, curr, action="R01", shots=0):
        return shaped_terms(prev, curr, view, shots, action, 10., c)
    for action, region, limit, approach, inside in (
            ("R01", "red_supply", 88, .08, .14), ("R02", "red_outpost", 88, .08, .14)):
        x, y = np.mean(next(z["polygon"] for z in arena["zones"] if z["id"] == region), axis=0)
        prev = dict(low, x=x+8., y=y, hp=limit-1)
        assert np.isclose(terms(prev, dict(prev, x=x+5.), action)["r_recovery"], approach)
        assert terms(prev, dict(prev, x=x), action)["r_recovery"] == inside
        boundary = dict(prev, hp=limit)
        assert terms(boundary, dict(boundary, x=x), action)["r_recovery"] == 0.
    dead, healthy, empty = dict(low, alive=False, hp=0), dict(low, hp=400), dict(low, ammo=24)
    assert np.isclose(terms(low, dict(low, hp=140))["r_recovery"], .255)
    assert terms(empty, dict(empty, ammo=74))["r_recovery"] == .30
    assert terms(low, dead)["r_survival"] == -.80 and terms(dead, dead)["r_survival"] == -.08
    assert terms(healthy, healthy)["r_recovery"] == -.18
    for hp, ammo, expected in ((320,40,0.),(321,39,0.),(321,40,-.18)):
        point = dict(healthy, hp=hp, ammo=ammo, x=TARGET["R01"][0], y=TARGET["R01"][1])
        assert terms(point, point, "R01", 40)["r_recovery"] == expected
        assert terms(point, point, "D01", 40)["r_combat"] == 0.
    assert terms(low, dead, "D01", 40)["r_combat"] == 0.
    assert terms(low, low, "D01", 40)["r_combat"] == .10
    assert terms(empty, dict(empty, x=point["x"], y=point["y"]))["r_recovery"] == .14
    mid = dict(low, hp=160)
    assert np.isclose(terms(low, mid, "D01")["r_recovery"], .2825)
    assert np.isclose(terms(mid, healthy, "D01")["r_recovery"], .53)
    for hp in (152, 192, 220, 240, 259, 260):
        partial = dict(low, hp=hp)
        assert terms(partial, dict(partial, hp=hp+14), "D01")["r_recovery"] == 0.
        assert np.isclose(terms(partial, dict(partial, hp=hp+15), "D01")["r_recovery"], .220625 if hp<260 else 0.)
    assert terms(empty, dict(dead, ammo=100))["r_recovery"] == 0.
    assert np.isclose(terms(empty, dict(healthy, ammo=74), "D01")["r_recovery"], .9125)
    def at(action, **fields):
        x,y = TARGET[action]
        return dict(low, x=x, y=y, **fields)
    dry = dict(low, ammo=10, hp=360, weak=False)
    for action, expected in (("R01", .14), ("R02", 0.)):
        dest = at(action, ammo=10, hp=360, weak=False)
        assert terms(dry, dest, action)["r_recovery"] == expected
    def zone(action, previous=0.):
        old = dict(positions["red_outpost"], progress=previous)
        return shaped_terms(low, at(action), view, 0, action, 0., c, old)["r_zone"]
    positions["blue_outpost"].update(controller="blue", control="full")
    for owner, state, expected in (("red","full",(.03,.03,.26,.22,0.)),
                                   ("red","temporary",(.33,.35,0.,0.,0.)),
                                   ("blue","full",(.28,.30,0.,0.,.28))):
        home.update(controller=owner, control=state)
        np.testing.assert_allclose([zone(a) for a in ("D01","D02","A01","A02","D04")], expected)
    home["progress"] = 2.
    np.testing.assert_allclose([zone("D01", p) for p in (1.,2.,3.)], [.33,.33,.28])
    ally = at("D02", team="red", slot=3)
    view["robots"] = [ally]
    assert zone("A01") == .26 and zone("A02") == .22 and zone("D04") == .08
    for invalid in (dict(weak=True), dict(alive=False), dict(team="blue"), dict(slot=7)):
        view["robots"] = [ally | invalid]
        assert zone("A02") == 0. and zone("D04") == .28
    weak = at("A01", hp=40, weak=True)
    assert terms(weak, at("D01",hp=40,weak=True), "R02")["r_recovery"] == 0.
    x,y = TARGET["R01"]
    assert terms(dict(weak,x=x+14,y=y), dict(weak,x=x+6,y=y), "R01")["r_recovery"] == .26
    home.update(controller="red", control="temporary")
    np.testing.assert_allclose([zone("D02", p) for p in (1.,2.,3.)], [.30,.35,.35])
    c.update(own_outpost_transition=1, enemy_outpost_transition=1)
    np.testing.assert_allclose([zone("D01"), zone("A01")], [.63, .35])
    home.update(controller="red", control="full", progress=0.)
    positions["blue_outpost"]["controller"] = "red"
    np.testing.assert_allclose([zone("A01"), zone("A02")], [.49, .43])
    c.update(own_outpost_transition=0, enemy_outpost_transition=0)
    assert zone("A01") == .14 and zone("A02") == .08
    weak = at("D01", weak=True)
    t = terms(weak, weak, "D01", 30)
    assert t["r_zone"] == t["r_combat"] == t["r_recovery"] == 0. and t["r_weak"] == -.14
    assert terms(weak, at("D01"), "D01")["r_recovery"] == .55
    assert terms(weak, dict(weak, hp=150), "R02")["r_recovery"] == .14
    assert terms(weak, dead, "R01")["r_recovery"] == 0.
    assert terms(dict(weak,hp=400), at("R01"), "R01")["r_recovery"] == .55+.14
    rule = HeuristicSentryPolicy()
    with CalibratedTacticalEnv() as proxy:
        base, _ = proxy.reset(seed=42)
        assert base.shape == (51,) and proxy.observation_space.contains(base)
        proxy.me.update(weak=True, invulnerable=True)
        proxy.cover = True, False
        for area, seconds in zip(proxy.ref["positions"].values(), (2., 6.)):
            area["progress"] = seconds
        np.testing.assert_allclose(proxy.observe(0)[45:], [1.,1.,.4,1.,1.,0.])
        def choose(hp, own, *, weak=0, ammo=300, cover=0, home=0, attack=None, clock=0, enemy=-1, recover=True, blocked=()):
            obs = base.copy()
            obs[2],obs[3],obs[26] = hp, ammo/300, (1.,.5,-1.)[own]
            obs[27] = enemy
            obs[45:51] = weak, 0, home, clock, cover, 0
            if attack:
                obs[33+ORDER.index(attack)] = 1
            mask = legal(hp*400,own)
            for key in blocked:
                mask[ORDER.index(key)] = False
            i = rule.predict(obs, mask, allow_recovery=recover)
            assert mask[i]
            return ORDER[i]
        assert choose(.23,0) == "R02" and choose(.24,0) == "A01"
        assert choose(.19,2) == "D03" and choose(.35,1) == "A01"
        assert choose(.44,0) == choose(.9,0,ammo=10) == "A01"
        assert choose(1,0,weak=1) == "D01" and choose(.5,2,weak=1) == "R01"
        assert choose(.1,0,weak=1) == "R02" and choose(.1,0,recover=False) == "A01"
        assert choose(.1,2,weak=1,attack="A01",enemy=1.) == "A01"
        assert choose(.1,2,weak=1,attack="A01",enemy=.5) == "R01"
        assert choose(.1,0,weak=1,attack="A01",enemy=.5) == "R02"
        assert choose(.1,0,attack="A01",enemy=1.) == "A01"
        assert choose(1,2,ammo=10) == "D03" and choose(.1,2,recover=False) == "D03"
        assert choose(.25,2,attack="A01",clock=.4) == "A01"
        assert choose(.25,2,attack="A02",clock=.39) == "D03"
        assert choose(.8,2,cover=1) == choose(.8,2,home=.3) == "A01"
        assert choose(.8,2,blocked=("D03",)) == "D02" and choose(.8,0,blocked=("A01",)) == "A02"
        raw = dict(action_mask=legal(400,0), valid=np.ones(36,bool), continuous={2:1.}, discrete={12:True})
        assert ORDER[rule.predict(raw)] == "A01"
        for action, own, hp_after in (("R02",0,248),("D02",0,148),("D01",1,148),("A01",0,73)):
            proxy.reset(seed=42)
            if own:
                proxy.ref["positions"]["red_outpost"]["control"] = "temporary"
            proxy.me.update(hp=160, x=TARGET[action][0], y=TARGET[action][1])
            proxy.observe(0)
            proxy.noise[0,4] = .5
            proxy.step(ORDER.index(action))
            assert proxy.me["hp"] == hp_after
        for card, remaining in (("R01",110),("R02",0)):
            proxy.reset(seed=42)
            proxy.me.update(hp=160, ammo=10, x=TARGET[card][0], y=TARGET[card][1])
            proxy.observe(0)
            proxy.step(ORDER.index(card))
            assert proxy.me["ammo"] == remaining
        proxy.reset(seed=42)
        proxy.noise[:] = .9
        proxy.noise[0,1] = .1
        proxy.step(ORDER.index("R01"))
        assert proxy.wave == 4 and proxy.q[0] == 2
        proxy.step(ORDER.index("R01"))
        assert proxy.wave == 3
        proxy.me.update(x=TARGET["D04"][0], y=TARGET["D04"][1])
        proxy.ref["positions"]["red_outpost"].update(controller="blue", control="full")
        proxy.observe(0)
        proxy.step(ORDER.index("D04"))
        assert proxy.wave == 1 and proxy.q[0] == 1
        # Force a physical loss in the proxy and wait for its normal three-window revival.
        proxy.reset(seed=42)
        proxy.me.update(hp=10, x=TARGET["A01"][0], y=TARGET["A01"][1])
        proxy.noise[:] = .9
        proxy.observe(0)
        a = ORDER.index("A01")
        proxy.step(a)
        assert not proxy.me["alive"] and proxy.wait == 3
        for _ in range(3):
            proxy.step(a)
        me = proxy.me
        assert (me["x"],me["y"]) == TARGET["A01"] and me["hp"] == 40 and me["weak"] and me["invulnerable"]
        assert proxy.step(a)[4]["shots"] == 0 and proxy.me["hp"] == 40 and proxy.q[1] == 2
        proxy.step(ORDER.index("R01"))
        assert proxy.me["weak"]
        proxy.step(ORDER.index("R01"))
        assert not proxy.me["weak"] and proxy.me["hp"] > 40
        for card, key in (("D01","red_outpost"),("A01","blue_outpost")):
            proxy.reset(seed=42)
            proxy.ref["positions"][key].update(controller="red", control="full")
            proxy.me.update(hp=40, weak=True, invulnerable=True, x=TARGET[card][0], y=TARGET[card][1])
            proxy.respawn, proxy.protected = 0, 6
            proxy.observe(0)
            proxy.step(ORDER.index(card))
            assert not proxy.me["weak"] and proxy.me["invulnerable"] and proxy.me["hp"] > 40
    with CalibratedTacticalEnv(training=True) as train_env, CalibratedTacticalEnv() as test_env:
        for seed in range(32):
            start, _ = train_env.reset(seed=seed)
            np.testing.assert_array_equal(test_env.reset(seed=seed)[0], base)
            if train_env.wave:
                assert train_env.previous == "A01" and start[26] == -1.
                assert (train_env.me["x"], train_env.me["y"]) == TARGET["A01"]
                revived = train_env.wave == 2
                assert train_env.me["hp"] == (40 if revived else 400)
                assert train_env.me["weak"] == train_env.me["invulnerable"] == revived
                assert train_env.protected == (6 if revived else 0)
            else:
                np.testing.assert_array_equal(start, base)
        assert set(train_env.starts) == {0, 2, 3}
    for base in (-10., -3., -2.75, 0., 3., 3.5, 10.):
        normal = shaped_terms(low, low, view, 0, "D01", base, c)
        changed = shaped_terms(low, low, view, 0, "D01", base-.5, dict(c, unjustified_switch_penalty=-.5))
        assert normal["r_v1"] == changed["r_v1"] and changed["r_switch_adj"] == -.15
        assert np.isclose(sum(changed.values()) - sum(normal.values()), -.15, rtol=0, atol=1e-15)
    with patch.object(Path, "is_file", return_value=False):
        for cores in range(1, 257):
            with patch.object(os, "cpu_count", return_value=cores), patch.object(os, "sched_getaffinity", return_value=range(cores)):
                n = auto_envs()
                assert 2 <= n <= 32 and n * 64 % 128 == 0
    # Inject a known extreme V1 only into the wrapper's accounting unit test.
    with SentryTrainingWrapper(duration=60) as env:
        env.session.last = {"selected": "D01"}
        env.me, env.battle = healthy, SimpleNamespace(shots=0, diagnostics=[])
        env.v1, env.shaped, env.episode_seed = 0., 0., 42
        with patch.object(env.session, "_view", SimpleNamespace(data=view)), \
             patch.object(env.env, "step", return_value=(None, 10., True, False, {"components": c})), \
             patch.object(env, "_features", return_value=None):
            *_, info = env.step(ORDER.index("D01"))
        assert info["shaped_terms"]["r_v1"] == .75 and info["reward_v1"] == info["episode_reward_v1"] == 10.
    print("unit PASS features=51 scoped cover/weak/invulnerable/progress, card direction and transitions")
    print("unit PASS weak=-0.14 zone=combat=0 clear=0.55 approach=0.08 lost_weak_R01=0.26 inside=0.14 healthy_R01=-0.18")
    print("unit PASS hp=360 ammo=10 weak=False R01=0.14 R02=0.00 supply_only=True")
    print("unit PASS heal_25_40=0.2825 heal_40_100=0.53 reload=0.30 death=-0.80 down=-0.08")
    print("unit PASS tactical_v2 hp<0.24 lock=2s attack=A01 defense=D03 legal fallback and legacy mask")
    print("unit PASS training starts=standard/lost/lost_weak test starts=standard wave=4->3->1 fortress=True revive=in_place hp=40")
    print(f"unit PASS r_v1=0.75 reward_v1=episode_reward_v1=10.0 switch_delta=-0.15 cores=1..256 auto_envs={auto_envs()}")


def training(directory):
    if cpus := os.getenv("M3_TRAIN_CPUS"):
        os.sched_setaffinity(0, map(int, cpus.split(",")))
    a = parse_args(["--output-dir", directory, "--duration", "60", "--n-envs", "6", "--n-steps", "8",
                    "--batch-size", "24", "--total-timesteps", "96", "--lr", "3e-4", "--lr-end", "1e-4"])
    assert torch.multiprocessing.get_sharing_strategy() == "file_system"
    rows, delta = train(a, baselines=False)
    header, *updates = json.loads((a.output_dir/"training_log.json").read_text())
    assert tuple(header["feature_names"]) == FEATURE_NAMES and updates == rows
    model = MaskablePPO.load(a.output_dir/"final.zip", device="cpu")
    assert model.observation_space.shape == (51,) and model.num_timesteps == 96 and [r["steps"] for r in rows] == [48, 96]
    rates = [model.lr_schedule(1.)] + [r["learning_rate"] for r in rows]
    np.testing.assert_allclose(rates, [3e-4, 2e-4, 1e-4], rtol=1e-8)
    assert np.isfinite(delta) and delta > 0 and all(np.isfinite(r["value_loss"]) for r in rows)
    print(f"train PASS sharing=file_system steps=96 updates=2 lr={' -> '.join(f'{v:.4f}' for v in rates)} "
          f"actor_head_delta_L2={delta:.8f} features=51 final.zip=loaded", flush=True)


def verify(duration):
    for file, count in (("evaluation_summary", 6), ("per_episode_details", 16), ("counterfactual_hp_probe", 8)):
        path = OUT/(file+".csv")
        with path.open() as f:
            data = list(csv.DictReader(f))
        assert len(data) == count
        if count == 16:
            assert {(r["policy"], int(r["test_seed"])) for r in data} == {
                (p, s) for p in evaluate_all.POLICIES for s in range(10001, 10005)}
            assert all(int(r["steps"]) == duration // 5 for r in data)
        if count == 8:
            for r in data:
                assert np.isclose(sum(float(r[k]) for k in ORDER), 1.)
                assert len(json.loads(r["base_obs"])) == 51
                mask = json.loads(r["base_mask"])
                if r["scenario"] == "full":
                    mask[ORDER.index("R02")] = float(r["self_hp_ratio"]) < 1.
                assert mask == json.loads(r["action_mask"])
        print(path.name, f"rows={count} bytes={path.stat().st_size}")
    for file in ("training_curves.png", "evaluation_comparison.png"):
        path = OUT/file
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        print(file, f"bytes={path.stat().st_size}")


def deadline(*_):
    raise TimeoutError("local acceptance exceeded its 176 s execution budget")


def main(eval_duration, resume):
    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, max(.01, 176-(perf_counter()-START)))
    rewards()
    gc.freeze()
    gc.set_threshold(50000)
    print("MaskablePPO seed=42 duration=60 n_envs=6 n_steps=8 batch_size=24 total_timesteps=96 ent_coef=0.015", flush=True)
    with TemporaryDirectory(dir=ROOT) as directory:
        if resume:
            header, *rows = json.loads((resume/"training_log.json").read_text())
            assert tuple(header["feature_names"]) == FEATURE_NAMES and [r["steps"] for r in rows] == [48,96]
            assert (resume/"best.zip").read_bytes() == (resume/"final.zip").read_bytes()
            model = MaskablePPO.load(resume/"best.zip", device="cpu")
            assert model.num_timesteps == 96 and model.seed == 42 and model.observation_space.shape == (51,)
            np.testing.assert_allclose([r["learning_rate"] for r in rows], [2e-4, 1e-4])
            print("resume evaluation steps=96 features=51 best=final sha256=" + sha256((resume/"best.zip").read_bytes()).hexdigest())
            directory = str(resume)
        else:
            training(directory)
        evaluate_all.main(["--run-dirs", directory, "--duration", str(eval_duration), "--test-episodes", "4",
                           "--first-test-seed", "10001", "--n-workers", "4", "--output-dir", str(OUT)])
    verify(eval_duration)
    assert not mp.active_children() and not any(p.read_text().strip() for p in Path("/proc/self/task").glob("*/children"))
    elapsed = perf_counter()-START
    assert elapsed < 180
    print(f"M3.6 PASS fresh_51_model=True children=0 elapsed_s={elapsed:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true", help="reward and batching tests without reading any run")
    parser.add_argument("--eval-duration", type=int, choices=(30,60), default=60)
    parser.add_argument("--resume-96", type=Path, help="Retry evaluation after a completed smoke training run")
    args = parser.parse_args()
    if args.unit_only:
        rewards()
        assert not mp.active_children() and not any(p.read_text().strip() for p in Path("/proc/self/task").glob("*/children"))
        print(f"smoke_m3 unit-only PASS elapsed_s={perf_counter()-START:.3f} children=0")
    else:
        main(args.eval_duration, args.resume_96)
