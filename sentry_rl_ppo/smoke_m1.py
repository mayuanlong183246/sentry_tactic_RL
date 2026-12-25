from time import perf_counter
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from sentry_rl.action_points import CONTRACT, public_geometry
from sentry_rl.decision import ORDER
from sentry_rl.gym_env import DecisionGymEnv
from sentry_rl.point_geometry import convert_field_axes, in_zone
from sentry_rl_ppo.armed_backend import ROOT, FastDecisionSession, RunConfig
from sentry_rl_ppo.heuristic_policy import HeuristicSentryPolicy


def geometry(root):
    g = public_geometry()
    print("[1] geometry | field_xy | inside_zones | errors | warnings | availability @ tick 1")
    for team, other in (("red", "blue"), ("blue", "red")):
        with FastDecisionSession(RunConfig(team=team, duration=1), root) as s:
            s.reset(seed=42)
            rows = s.eligibility()
            assert [k for k in ORDER if not rows[k]["configured"]] == ["M04"]
            for key in ORDER:
                if key == "M04":
                    continue
                p = s.registry.resolve_target(key, team, s.registry.config_version)
                zone = "own:outpost" if key == "R02" else CONTRACT["actions"][key]["zone"]
                pt = convert_field_axes(p.x, p.y, g.layout["width"], g.layout["height"])
                inside = [k for k, z in g.zones.items() if in_zone(pt, z)]
                err, warn = g.inspect(team, p.x, p.y, zone)
                row = rows[key]
                print(team, key, (p.x, p.y), inside, err, warn, row["available"], row["reasons"])
                assert not err and row["supported"] and "位于对应控制区外" not in str(row)
                if zone:
                    side, kind = zone.split(":")
                    assert f"{team if side == 'own' else other}_{kind}" in inside
                if key in ("A01", "D01", "D04"):
                    assert not warn


class MeteredSession(FastDecisionSession):
    def _advance(self, *args):
        model = super()._advance(*args)
        battle = self._engine._battle
        f, cmd = battle.frames[-1], battle.actions[-1]["red"]["7"]
        robot = next(r for r in f["robots"] if r["id"] == "red-7")
        shots = sum(e["tick"] == f["tick"]-1 and e["type"] == "shot" and e["robot"] == "red-7"
                    for e in f["events"])
        self.samples.append((cmd.get("aim") is not None, bool(cmd.get("fire")), shots,
                             robot["ammo"], robot["heat"], robot["posture"]))
        return model


def episode(root):
    print("[2] red-7 seed=42 | Reward V1.0 | q=(own,enemy) 0=full 1=temporary 2=opponent")
    print("step tick action result q control ownQ enemyQ ownDamage enemyDamage hp switch total seconds")
    s = MeteredSession(duration=60, output_dir=root, record_disk=False)
    s.samples, actions, returns = [], [], []
    policy = HeuristicSentryPolicy()
    with DecisionGymEnv(s) as env:
        obs, _ = env.reset(seed=42)
        game = s._engine
        print("initial q", s.policy().values[34:36])
        for i in range(12):
            start = perf_counter()
            mask = env.action_masks()
            a = policy.predict(obs, mask)
            assert mask[a] and obs["action_mask"][a]
            obs, r, end, trunc, info = env.step(a)
            actions.append(ORDER[a])
            returns.append(r)
            c = info["components"]
            parts = (c["control_delta"], c["own_outpost_transition"], c["enemy_outpost_transition"],
                     c["own_outpost_damage"], c["enemy_outpost_damage"], c["hp_reward"],
                     c["unjustified_switch_penalty"], c["total_reward"])
            print(i+1, info["tick"], ORDER[a], info["result"], s.policy().values[34:36],
                  *(f"{x:g}" for x in parts), f"{perf_counter()-start:.3f}")
            for change in s.last["reward"]["changes"]:
                print("  q", change["tick"], change["side"], change["edge"])
            assert end == (i == 11) and not trunc and r == c["total_reward"]
        aims, fire, shots, ammo, heat, poses = zip(*s.samples)
        wins = sum(e.state == "SUCCEEDED" for e in s._execution.events)
        print("actions", *actions, "SUCCEEDED", wins, "reward", f"{sum(returns):.6f}")
        print("red-7 aims", sum(aims), "fire_ticks", sum(fire), "fires", sum(shots), "postures", sorted(set(poses)))
        print("ammo first/last/min/max", ammo[0], ammo[-1], min(ammo), max(ammo),
              "heat first/last/min/max", *(round(x, 3) for x in (heat[0], heat[-1], min(heat), max(heat))))
        assert sum(aims) and sum(shots) and len(aims) == 1200 and len(game._battle.actions) == 2
        assert all(7 in w.slots and w.calls == 600 and not w.errors for w in game.worker_status())
        print("worker_calls", [w.calls for w in game.worker_status()], "timeout_s", game._battle.metadata["decision_timeout_s"])
    assert game.reaped
    print("reaped", game.reaped, "last_reason", s.last["reason"])


def repeat(root):
    print("[3] seed=42 x2 | 15s | fixed D01 D01 D01")
    runs, engines = [], []
    with DecisionGymEnv(FastDecisionSession(duration=15, output_dir=root)) as env:
        for _ in range(2):
            obs, _ = env.reset(seed=42)
            engines.append(env.session._engine)
            trace = [(obs, None)]
            for i in range(3):
                a = ORDER.index("D01")
                assert env.action_masks()[a]
                obs, r, end, trunc, _ = env.step(a)
                assert end == (i == 2) and not trunc
                trace.append((obs, r))
            runs.append(trace)
    for i, ((x, r), (y, t)) in enumerate(zip(*runs, strict=True)):
        assert r == t and x.keys() == y.keys()
        for k in x:
            np.testing.assert_array_equal(x[k], y[k], strict=True)
        print("step", i, "arrays_equal", len(x), "rewards", r, t)
    assert all(e.reaped for e in engines)
    print("reaped", [e.reaped for e in engines])


if __name__ == "__main__":
    start = perf_counter()
    with TemporaryDirectory(dir=ROOT) as d:
        root = Path(d)
        geometry(root)
        episode(root)
        repeat(root)
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        print("[4] output_bytes", size, "elapsed_s", round(perf_counter()-start, 3))
        assert size == 0 and not list(root.iterdir()) and perf_counter()-start < 90
    print("M1 PASS")
