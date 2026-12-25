"""Team-relative features and training rewards over the authorized sentry view."""
from math import dist, hypot
import gymnasium as gym
import numpy as np
from sentry_rl.decision import ORDER
from sentry_rl.gym_env import DecisionGymEnv
from sentry_rl.point_geometry import in_zone
from sentry_rl.policy_observation import NAMES
from sentry_rl_ppo.armed_backend import FastDecisionSession, RunConfig

FEATURE_NAMES: tuple[str, ...] = (
    *NAMES[:3], "self_ammo_ratio", "self_heat_ratio", "visible_enemies_ratio",
    "nearest_enemy_dist_ratio", "nearest_enemy_hp_ratio",
    *(f"ally_{i}_{k}" for i in (1, 3, 4) for k in ("hp_ratio", "x", "y")),
    *NAMES[23:30], *NAMES[32:36], NAMES[42], NAMES[39], NAMES[41], "task_elapsed_s",
    "task_active_flag", *(f"action_{a}" for a in ORDER),
    "self_weak", "self_invulnerable", "own_outpost_progress", "enemy_outpost_progress",
    "ally_covers_own", "ally_covers_enemy")
assert len(FEATURE_NAMES) == 51


def ratio(r):
    return r["hp"] / max(1, r["max_hp"])


def covers(view, side):
    cards = [z for z in view["arena"]["zones"] if z["id"] in (side+"_central", side+"_outpost")]
    return any(r["team"] == view["team"] and r["slot"] in (1, 3, 4) and r["alive"] and not r.get("weak")
               and any(in_zone((r["x"], r["y"]), z) for z in cards) for r in view.get("robots", ()))


def holding(area, previous, team):
    # Progress counts *against* the current holder. A change of holder resets the clock.
    if not previous or previous["controller"] != area["controller"]:
        return area["controller"] == team
    now, old = (float(p.get("progress", 0.)) for p in (area, previous))
    return now <= old if area["controller"] == team else now >= old and now > 0.


def shaped_terms(prev, curr, view, shots, selected, v1, c, prev_area=None):
    zone = recovery = combat = 0.
    team = view["team"]
    enemy = "blue" if team == "red" else "red"
    positions = view["referee"]["positions"]
    own_area, enemy_area = positions[team+"_outpost"], positions[enemy+"_outpost"]
    own_full = own_area["controller"] == team and own_area["control"] == "full"
    enemy_full = enemy_area["controller"] == team and enemy_area["control"] == "full"
    ally_home = covers(view, team)
    hp, ammo = ratio(prev), prev["ammo"]
    was_weak, weak = bool(prev.get("weak")), bool(curr.get("weak"))
    if curr["alive"]:
        pt = curr["x"], curr["y"]
        zones = view["arena"]["zones"]
        inside = {z["id"] for z in zones if in_zone(pt, z)}
    if curr["alive"] and not weak:
        if team+"_central" in inside or team+"_outpost" in inside:
            if own_full:
                zone += .03
            else:
                zone += .30 if team+"_central" in inside else .28
                if holding(own_area, prev_area, team):
                    zone += .05
            if c["own_outpost_transition"] > 0:
                zone += .35
        if enemy+"_central" in inside or enemy+"_outpost" in inside:
            if own_full or ally_home:
                outpost = enemy+"_outpost" in inside
                if enemy_full:
                    zone += .14 if outpost else .08
                else:
                    zone += .26 if outpost else .22
            if c["enemy_outpost_transition"] > 0:
                zone += .35
        if own_area["controller"] == enemy and team+"_fortress" in inside:
            zone += .08 if ally_home else .28
        if team+"_supply" not in inside:
            combat = min(.005*shots, .10)

        if was_weak:
            recovery += .55
        gain = curr["hp"] - prev["hp"]
        if hp < .65 and gain >= 15:
            recovery += .20 + .55 * gain / max(1., curr["max_hp"])
    if curr["alive"]:
        need_r01 = was_weak or hp < .22 or ammo < 25
        need_r02 = (was_weak or hp < .22) and own_full
        if (selected == "R01" and need_r01) or (selected == "R02" and need_r02):
            target = team + ("_outpost" if selected == "R02" else "_supply")
            if target in inside:
                recovery += .14
            else:
                z = next(z for z in zones if z["id"] == target)
                center = np.mean(z["polygon"], axis=0) if z.get("polygon") else (z["x"], z["y"])
                approach = max(0., dist((prev["x"], prev["y"]), center) - dist(pt, center))
                scale = .26 if was_weak and not own_full and selected == "R01" else .16
                recovery += scale * min(approach / 6., 1.)
        if ammo < 25 and curr["ammo"] - ammo >= 50:
            recovery += .30
    if not was_weak and hp > .80 and ammo >= 40 and selected == "R01":
        recovery -= .18
    sw = float(c["unjustified_switch_penalty"])
    return dict(r_v1=.25 * float(np.clip(v1 - sw, -3., 3.)), r_switch_adj=-.15 if sw < 0 else 0.,
                r_zone=zone, r_combat=combat, r_recovery=recovery, r_weak=-.14 if weak else 0.,
                r_survival=0. if curr["alive"] else (-.80 if prev["alive"] else -.08))


class SentryTrainingWrapper(gym.Wrapper):
    def __init__(self, env=None, *, duration=180, team="red", excluded_seeds=()):
        super().__init__(env or DecisionGymEnv(FastDecisionSession(RunConfig(duration=duration, team=team))))
        self.session = self.env.session
        self.next_seed = self.session.config.seed
        self.excluded_seeds = excluded_seeds
        self.observation_space = gym.spaces.Box(-5., 5., (len(FEATURE_NAMES),), np.float32)

    def action_masks(self):
        mask = self.env.action_masks()
        if not mask.any() and self.session.phase.value == "RUNNING":
            # DecisionGymEnv sends None when incapacitated. Keep one deterministic no-op index.
            mask[ORDER.index(self.previous or "D01")] = True
        return mask

    def _features(self):
        s, d = self.session, self.session._view.data
        v = s.policy().values
        allies = {r["slot"]: r for r in d["robots"] if r["team"] == d["team"]}
        me = self.me = allies[7]
        def xy(r):
            # field_position rotates both teams. Mirror blue once more to align friendly spawns.
            x, y = r["x"]/28, r["y"]/15
            return (1-x, 1-y) if d["team"] == "red" else (x, y)
        def dist(r):
            return hypot(me["x"]-r["x"], me["y"]-r["y"])
        nearest = min(d["enemies"], key=dist, default=None)
        vec = [*xy(me), ratio(me), min(me["ammo"]/300, 2), min(me["heat"]/max(1, me["max_heat"]), 1.5),
               min(len(d["enemies"])/5, 1), min(dist(nearest)/28, 1) if nearest else 1, ratio(nearest) if nearest else 0]
        for slot in (1, 3, 4):
            r = allies[slot]
            vec.extend([ratio(r) if r["alive"] else 0, *xy(r)])
        team = d["team"]
        control = d["referee"]["control"]
        vec.extend([(v[23] or 0)/420, min(control[team]/200, 2), min(control["blue" if team=="red" else "red"]/200, 2),
                    *((v[i] or 0)/scale for i, scale in zip(range(26, 30), (10000, 1000, 10000, 1000))),
                    *({0: 1, 1: .5, 2: -1}.get(k, 0) for k in v[32:36])])
        active = s.in_flight()
        vec.extend([*np.clip([(v[42] or 0)/400, (v[39] or 0)/1000, (v[41] or 0)/1000], -1, 1),
                    min((v[63] or 0)/25, 1), active is not None, *(k == (active or self.previous) for k in ORDER)])
        sides = team, "blue" if team == "red" else "red"
        areas = d["referee"]["positions"]
        vec.extend([bool(me.get("weak")), bool(me.get("invulnerable")),
                    *(min(float(areas[t+"_outpost"].get("progress", 0.))/5., 1.) for t in sides),
                    *(covers(d, t) for t in sides)])
        return np.clip(vec, -5., 5.).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        seed = self.next_seed if seed is None else seed
        while seed in self.excluded_seeds:
            seed += 1
        self.episode_seed = seed
        self.next_seed, self.previous = seed+1, None
        self.v1 = self.shaped = 0.
        _, info = self.env.reset(seed=seed, options=options)
        self.battle = self.session._engine._battle
        return self._features(), info

    def step(self, action):
        prev, before = self.me, self.battle.shots
        view = self.session._view.data
        prev_area = view["referee"]["positions"][view["team"]+"_outpost"]
        _, r, end, trunc, info = self.env.step(action)
        if self.battle.diagnostics:
            raise RuntimeError(self.battle.diagnostics[-1])
        selected = self.session.last["selected"]
        self.previous = selected or self.previous
        obs = self._features()
        shots = self.battle.shots-before
        terms = shaped_terms(prev, self.me, self.session._view.data, shots, selected, float(r), info["components"], prev_area)
        reward = sum(terms.values())
        self.v1 += float(r)
        self.shaped += reward
        info.update(reward_v1=float(r), shaped_terms=terms, shots=shots, selected=selected, episode_seed=self.episode_seed)
        if end or trunc:
            info.update(episode_reward_v1=self.v1, episode_shaped_reward=self.shaped)
        return obs, reward, end, trunc, info
