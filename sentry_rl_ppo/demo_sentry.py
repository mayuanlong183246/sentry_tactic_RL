"""Run one native RMUC 2027 episode and export an offline sentry decision replay."""
import argparse
import base64
import gc
import gzip
import json
from hashlib import sha256
from math import cos, dist, sin
from pathlib import Path

import numpy as np
import torch
from rmuc_arena.engine import DT, arena_map
from sentry_rl.decision import PERIOD
from sentry_rl.gym_env import DecisionGymEnv
from sentry_rl.point_geometry import convert_field_axes
from sentry_rl_ppo.armed_backend import FastDecisionSession, ROOT, RunConfig, STOCK
from sentry_rl_ppo.env_wrapper import FEATURE_NAMES, ORDER, SentryTrainingWrapper
from sentry_rl_ppo.heuristic_policy import HeuristicSentryPolicy
from sentry_rl_ppo.train_ppo import MaskablePPO, make_model, output_path, parse_args

TEAMS = ("red", "blue")
LEGACY = "legacy_45_feature_checkpoint"
BOT_KEYS = "id team slot role x y hp max_hp ammo heat max_heat alive weak invulnerable".split()
FILES = ("demo_trace.json", "demo_replay.html", "demo_summary.png")


def anchors(session):
    reg = session.registry
    points = {}
    for name in ORDER:
        if name != "M04":
            p = reg.resolve_target(name, session.config.team, reg.config_version)
            points[name] = convert_field_axes(p.x, p.y, 28, 15)
    return points


def field(team):
    """Use the same Arena polygons and label offsets in both renderers."""
    layout = arena_map("rmuc2027")
    walls = []
    for r in layout["obstacles"]:
        a, w, h = r["rotation"], r["w"]/2, r["h"]/2
        walls.append([(r["x"]+w+x*cos(a)-y*sin(a), r["y"]+h+x*sin(a)+y*cos(a))
                      for x, y in ((-w,-h), (w,-h), (w,h), (-w,h))])
    # D01 and R02 are <10 cm apart. Separate the labels, never the anchors.
    offsets = dict(A01=(1.35,.52), A02=(1.2,.55), A04=(1.22,.64), D01=(1.3,-.37),
                   D02=(-1.25,.56), D03=(-1.25,-.58), D04=(-1.12,1.02), M01=(-1.23,.53),
                   M02=(1.25,-.6), R01=(1.15,-.82), R02=(-1.28,-.64))
    sign = 1 if team == "red" else -1
    return dict(terrain=[t["polygon"] for t in layout["terrain"]], obstacles=walls,
                zones=layout["zones"], bases=layout["bases"], outposts=layout["outposts"],
                offsets={k:(x*sign,y*sign) for k,(x,y) in offsets.items()})


class ReplaySession(FastDecisionSession):
    """One-way tap after the original advance, including unsampled ticks."""
    def __init__(self, config, stride):
        super().__init__(config, fast=True, record_disk=False)
        self.stride = stride

    def reset(self, seed=None):
        self.frames, self.pending, self.postures = [], [], set()
        return super().reset(seed)

    def _advance(self, *args):
        model = super()._advance(*args)
        f = self._engine._battle.frames[-1]
        t = f["tick"]
        me = next(r for r in f["robots"] if r["id"] == self.config.team+"-7")
        self.postures.add(me["posture"])
        # Events use the source tick. Ignore history still present in later snapshots.
        self.pending.extend({k:e[k] for k in ("tick","robot","team","x","y","angle")}
                            for e in f["events"] if e["type"] == "shot" and e["tick"] == t-1)
        boundary = (t-1) % PERIOD == 0
        if (t-1) % self.stride == 0 or boundary or f["status"] == "finished":
            bots = [dict({k:r[k] for k in BOT_KEYS}, yaw=r["heading"], posture=r.get("posture"))
                    for r in f["robots"]]
            positions = {side+"_outpost":{k:f["positions"][side+"_outpost"][k]
                         for k in ("controller","control","progress")} for side in TEAMS}
            buildings = {b:{side:{k:f[b][side][k] for k in ("hp","max_hp")} for side in TEAMS}
                         for b in ("bases", "outposts")}
            shots = []
            for event in self.pending:
                prev = self.frames[-1] if self.frames else None
                sample_tick = event["tick"]+1
                if prev and prev["step_index"] == self.count and sample_tick-prev["tick"] < t-sample_tick:
                    prev["shots"].append(event)
                else:
                    shots.append(event)
            # A boundary frame is also the exact observation for the next decision.
            index = self.count + int(t > 1 and boundary and f["status"] == "running")
            self.frames.append(dict(tick=t, time_s=f["time"], step_index=index, robots=bots,
                                    positions=positions, control={s:f["teams"][s]["control"] for s in TEAMS},
                                    shots=shots, **buildings))
            self.pending.clear()
        return model


def load_model(path, allow_legacy_45=False):
    if path.suffix.lower() != ".zip" or not path.is_file():
        raise ValueError(f"Expected a MaskablePPO .zip file: {path}")
    model = MaskablePPO.load(path, device="cpu")
    shape = model.observation_space.shape
    if shape == (45,) and not allow_legacy_45:
        raise ValueError(f"{LEGACY}: expected (51,), got (45,). Pass --allow-legacy-45 for read-only replay.")
    if shape not in ((45,), (51,)) or getattr(model.action_space, "n", None) != len(ORDER):
        raise ValueError(f"Incompatible checkpoint: observation {shape}, actions {model.action_space}")
    return model


@torch.inference_mode()
def decide(policy, obs, mask, rng, stochastic):
    """The only dynamic inputs here are the wrapper's vector and safe mask."""
    if policy == "heuristic":
        p = np.zeros(len(ORDER))
        p[HeuristicSentryPolicy().predict(obs, mask)] = 1.
    elif policy == "masked_random":
        p = mask / mask.sum()
    else:
        obs_in = obs[:policy.observation_space.shape[0]]
        pi = policy.policy.get_distribution(torch.from_numpy(obs_in[None]), action_masks=mask[None])
        p = pi.distribution.probs[0].double().numpy()
    if not np.isclose(p.sum(), 1., atol=1e-6, rtol=0) or p[~mask].any() or (p < 0).any():
        raise ValueError("Invalid masked distribution")
    p = p / p.sum()  # Remove float32 summation error before sampling in float64.
    index = rng.choice(len(p), p=p) if stochastic or policy == "masked_random" else p.argmax()
    nz = p[p > 0]
    return int(index), p.tolist(), float(-nz @ np.log(nz)) or 0.


def authorized(env, obs):
    """Human-readable, pre-command facts. No global replay frame access."""
    s, me = env.session, env.me
    view = s._view.data
    enemies = view["enemies"]
    def distance(r):
        return dist((me["x"], me["y"]), (r["x"], r["y"]))
    near = min(enemies, key=distance, default=None)
    return dict(xy=obs[:2].tolist(), hp=me["hp"], max_hp=me["max_hp"], hp_ratio=float(obs[2]),
                ammo=me["ammo"], heat=me["heat"], max_heat=me["max_heat"], weak=bool(obs[45]),
                invulnerable=bool(obs[46]), visible_enemies=len(enemies),
                nearest_enemy=None if near is None else dict(distance_m=distance(near), hp=near["hp"],
                                                             max_hp=near["max_hp"]),
                allies={str(r["slot"]):dict(alive=r["alive"], hp=r["hp"], max_hp=r["max_hp"],
                        xy=obs[9+3*i:11+3*i].tolist()) for i,slot in enumerate((1,3,4))
                        for r in view["robots"] if r["team"] == view["team"] and r["slot"] == slot},
                outposts={side:dict(state=float(obs[26+i]), progress_s=float(obs[47+i])*5,
                                    ally_cover=bool(obs[49+i])) for i,side in enumerate(("own","enemy"))},
                delta_hp_5s=round(float(obs[28])*400, 4) if s.count else None,
                in_flight=s.in_flight(), task_elapsed_s=float(obs[31])*25)


def episode(a):
    config = RunConfig(team=a.team, seed=a.seed, duration=a.duration)
    session = ReplaySession(config, a.sample_every_ticks)
    steps, rng = [], np.random.default_rng(a.seed)
    with SentryTrainingWrapper(DecisionGymEnv(session)) as env:
        if a.model:
            policy = load_model(a.model, a.allow_legacy_45)
        elif a.policy == "untrained":
            policy = make_model(parse_args(["--seed", str(a.seed)]), env)
        else:
            policy = a.policy
        dim = policy.observation_space.shape[0] if isinstance(policy, MaskablePPO) else 51
        if isinstance(policy, MaskablePPO):
            policy.policy.set_training_mode(False)
        meta = dict(policy="MaskablePPO" if a.model else a.policy, model=a.model.name if a.model else None,
                    sha256=sha256(a.model.read_bytes()).hexdigest() if a.model else None,
                    checkpoint=LEGACY if dim == 45 else "native_51", input_dim=dim,
                    training_steps=getattr(policy, "num_timesteps", None), seed=a.seed, team=a.team,
                    duration=a.duration, sample_every_ticks=a.sample_every_ticks, dt=DT,
                    stochastic=a.stochastic or policy == "masked_random")
        print(f"demo {meta['checkpoint']} {meta['model'] or a.policy} team={a.team}-7 seed={a.seed} "
              f"duration={a.duration}s stochastic={meta['stochastic']}", flush=True)
        obs, info = env.reset(seed=a.seed)
        if not Path(f"/proc/{env.battle.match.process.pid}/exe").samefile(STOCK):
            raise RuntimeError("Expected stock rmuc-sim")
        points = anchors(session)
        print("step   tick    HP  ammo  weak  legal  policy   p(a)     H  selected    command     result        shots   V1     sum_V1    shaped   sum_shaped")
        while True:
            rows, mask = session.eligibility(), env.action_masks()
            raw = [rows[k]["available"] for k in ORDER]
            idx, probs, entropy = decide(policy, obs, mask, rng, a.stochastic)
            step = dict(step_index=len(steps), tick=info["tick"], time_s=info["tick"]*DT,
                        obs=obs.tolist(), authorized=authorized(env, obs), raw_mask=raw,
                        reasons={k:rows[k]["reasons"] for k in ORDER}, wrapper_mask=mask.tolist(),
                        action_index=idx, probs=probs, entropy=entropy)
            session.postures.clear()
            obs, shaped, end, trunc, info = env.step(idx)
            selected = info["selected"] or "NO_COMMAND"
            # Switching can fail before submission. Preserve the wrapper's selection separately.
            command = selected if session.last["command_id"] else "NO_COMMAND"
            step.update(end_tick=info["tick"], selected=selected, command=command, target=points.get(selected),
                        result=info["result"], reason=session.last["reason"], shots=info["shots"],
                        postures=sorted(session.postures), end_alive=env.me["alive"],
                        components=info["components"], shaped_terms=info["shaped_terms"],
                        reward_v1=info["reward_v1"], shaped_reward=shaped,
                        cumulative_v1=env.v1, cumulative_shaped=env.shaped)
            steps.append(step)
            d = step["authorized"]
            print(f"{len(steps):4} {step['tick']:6} {d['hp_ratio']:5.0%} {d['ammo']:5} {int(d['weak']):5} "
                  f"{sum(raw):6} {ORDER[idx]:>7} {probs[idx]:6.1%} {entropy:5.2f}  {selected:<11} "
                  f"{command:<11} {info['result']:<13} {info['shots']:4} {info['reward_v1']:+7.3f} {env.v1:+9.3f} "
                  f"{shaped:+9.3f} {env.shaped:+11.3f}", flush=True)
            if trunc:
                raise RuntimeError("Episode truncated")
            if end:
                break
        summary = dict(steps=len(steps), frames=len(session.frames), tick=info["tick"],
                       time_s=session.frames[-1]["time_s"], shots=sum(s["shots"] for s in steps),
                       reward_v1=info["episode_reward_v1"], shaped_reward=info["episode_shaped_reward"],
                       alive_ratio=sum(s["end_alive"] for s in steps)/len(steps), end_alive=env.me["alive"],
                       succeeded=sum(s["result"] == "SUCCEEDED" for s in steps),
                       no_command=sum(s["command"] == "NO_COMMAND" for s in steps),
                       control=session.frames[-1]["control"])
    if not env.battle.reaped or session.pending:
        raise RuntimeError("Engine cleanup or replay flush failed")
    print("end", json.dumps(summary, allow_nan=False), "reaped=True", flush=True)
    trace = dict(meta=meta, feature_names=FEATURE_NAMES, actions=ORDER, action_points=points,
                 steps=steps, summary=summary)
    return trace, session.frames


def plot_summary(path, trace, frames, arena):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
    from matplotlib.patches import Circle, Polygon
    from matplotlib.ticker import MaxNLocator

    meta, rows = trace["meta"], trace["steps"]
    navy, teal, orange, muted = "#132941", "#007d79", "#c35417", "#50657a"
    colors = {"red":"#d84458", "blue":"#2878ce", None:"#8294a5"}
    n, team = len(rows), meta["team"]
    x = np.arange(1, n+1)
    ticks = x if n <= 16 else np.unique(np.linspace(1, n, 11).round().astype(int))
    fig = plt.figure(figsize=(15, 9.6), facecolor="white")
    def label(x, y, s, size=10, color=navy, weight="normal", ha="left"):
        fig.text(x, y, s, weight=weight, fontsize=size, color=color, ha=ha, va="center")
    def axes(rect):
        ax = fig.add_axes(rect)
        ax.tick_params(length=3, colors=muted, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#c6d3de")
        return ax

    label(.057,.962,"RMUC 2027     /     SENTRY 07",17,navy,"bold")
    label(.942,.962,f"{team.upper()}   •   {meta['model'] or meta['policy']}   •   {meta['checkpoint']}   /   "
          f"seed {meta['seed']}   /   {trace['summary']['time_s']:.1f} s",11,muted,ha="right")
    for left, y, title in ((.057,.893,"A    Sentry trajectory  /  Arena coordinates (m)"),
                           (.558,.893,"B    Masked policy  /  ○ executed    × no command"),
                           (.057,.444,"C    Authorized state  /  pre-decision"),
                           (.558,.444,"D    Cumulative returns  /  post-decision")):
        label(left,y,title,12,navy,"bold")
    ax = axes([.057,.558,.413,.307])
    ax.set(xlim=(0,28), ylim=(0,15), aspect="equal", xticks=range(0,29,4), yticks=range(0,16,3))
    ax.set_facecolor("#f8fafc")
    for p in arena["terrain"]:
        ax.add_patch(Polygon(p, facecolor="#e6edf2", edgecolor="#d0dbe2", lw=.45))
    for z in arena["zones"]:
        shape = Polygon(z["polygon"]) if z.get("polygon") else Circle((z["x"],z["y"]),z["radius"])
        shape.set(color=colors[z["owner"]], alpha=.19 if z["owner"] else .09)
        ax.add_patch(shape)
    for wall in arena["obstacles"]:
        ax.add_patch(Polygon(wall, color="#687e90", alpha=.68, lw=.2))
    for b, marker in (("bases","s"),("outposts","h")):
        for side,pt in arena[b].items():
            ax.scatter(*pt,s=58,c=colors[side],marker=marker,edgecolor="white",zorder=2)
    bot = next(i for i,r in enumerate(frames[0]["robots"]) if r["id"] == team+"-7")
    xy = np.array([[f["robots"][bot][k] for k in ("x","y")] for f in frames])
    times = np.array([f["time_s"] for f in frames])
    alive = np.array([f["robots"][bot]["alive"] for f in frames])
    valid = alive[1:] & alive[:-1]
    trail = LineCollection(np.stack([xy[:-1],xy[1:]],axis=1)[valid], cmap="viridis",
                           norm=Normalize(0,times[-1]), linewidth=2.3, capstyle="round", zorder=3)
    trail.set_array(times[1:][valid])
    ax.add_collection(trail)
    for i,marker in ((0,"o"),(-1,"*")):
        ax.scatter(*xy[i],marker=marker,s=66 if i==0 else 132,color=trail.cmap(0. if i == 0 else 1.),
                   edgecolor=navy,lw=.9,zorder=5)
    for key,pt in trace["action_points"].items():
        ax.scatter(*pt, s=12, c=navy, zorder=4)
        ax.annotate(key,pt,xytext=np.add(pt,arena["offsets"][key]),va="center",ha="center",
                    bbox=dict(boxstyle="round,pad=0.17",fc="white",ec="#c5cfd8",lw=.55),
                    arrowprops=dict(arrowstyle="-",color=navy,lw=.65),fontsize=7.3,
                    color=navy,weight="bold",zorder=6)
    def bar(image, left, text):
        cb = fig.colorbar(image, cax=fig.add_axes([left,.505,.19,.009]), orientation="horizontal")
        cb.ax.tick_params(labelsize=7.5,length=2,colors=muted)
        cb.ax.xaxis.set_major_locator(MaxNLocator(5))
        cb.outline.set_visible(False)
        label(left+.205,.509,text,9,muted)
    bar(trail,.066,"Time (s)     •  start    ★  finish")
    ax = axes([.558,.558,.384,.307])
    cmap = LinearSegmentedColormap.from_list("policy", ["#f2f6fa","#91dbcc","#1b9b99","#164c70","#132941"])
    heat = ax.imshow(np.array([r["probs"] for r in rows]).T,cmap=cmap,vmin=0,vmax=1,
                     aspect="auto",interpolation="nearest",extent=(.5,n+.5,11.5,-.5))
    ax.set(xticks=ticks,yticks=range(12),yticklabels=ORDER)
    for i,row in enumerate(rows,1):
        if row["command"] == "NO_COMMAND":
            ax.plot(i, row["action_index"],"x",ms=min(7,325/n),c="#b22b40",mew=1.7)
        else:
            for color,lw in ((navy,2.7),("#ffcf56",1.6)):
                ax.plot(i, ORDER.index(row["selected"]),"o",ms=min(7,325/n),mfc="none",mec=color,mew=lw)
    bar(heat,.558,"Probability    /    decision step")
    state = axes([.057,.206,.413,.19])
    total = axes([.558,.113,.384,.283])
    for ax in (state,total):
        ax.set(xlim=(.5,n+.5),xticks=ticks)
        ax.grid(axis="y",color="#dfe7ee",lw=.7)
        ax.set_axisbelow(True)
    o = np.array([r["obs"] for r in rows])
    for k, color, name in ((2,teal,"HP / max HP"),(3,"#5159b2","Ammo / 300")):
        state.plot(x,o[:,k]*100,lw=2,marker=".",ms=5,c=color,label=name)
    state.set(ylim=(0,max(110,105*o[:,3].max())),ylabel="Percent")
    state.tick_params(labelbottom=False)
    state.legend(frameon=False,ncol=2,loc="lower left",fontsize=9)
    band = axes([.057,.113,.413,.069])
    controls = np.searchsorted([-1.,0.,.5,1.],o[:,26:28].T)
    band.imshow(controls,cmap=ListedColormap(["#d97865","#cbd4de","#eac15d",teal]),vmin=0,vmax=3,
                aspect="auto",interpolation="nearest",extent=(.5,n+.5,1.5,-.5))
    band.set(yticks=[0,1],yticklabels=["Home","Away"],xticks=ticks,xlabel="Decision step")
    band.axhline(.5,lw=1.5,color="white")
    for j,(c,title) in enumerate(((teal,"Full"),("#bb790f","Temporary"),("#c95038","Opponent"),(muted,"Unknown"))):
        label(.056+j*.112,.025,"■  "+title,9,c)
    other = total.twinx()
    for ax, k, c, title in ((total,"v1",teal,"Official V1.0"),(other,"shaped",orange,"Shaped")):
        values = [r["cumulative_"+k] for r in rows]
        ax.plot(x,values,c=c,lw=2,marker="o" if k=="v1" else "s",ms=3.8,ls="-" if k=="v1" else "--")
        ax.tick_params(axis="y",colors=c,labelsize=9)
        ax.set_ylabel(title,color=c)
        ax.margins(y=.12)
        label(.558 if k=="v1" else .782,.025,f"{title}   {values[-1]:+.3f}",10,c,"bold")
    other.spines[:].set_visible(False)
    total.set_xlabel("Decision step")
    fig.savefig(path,dpi=180)
    plt.close(fig)


HTML = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>哨兵决策回放 · RMUC 2027</title>
<style>
:root{color-scheme:dark;--bg:#0a1019;--card:#101b29;--border:#263649;--muted:#9aadc1;--ink:#ecf3fe;--mint:#59e2bd;--gold:#ffcd70;--red:#ff7988;--blue:#6abaff;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace}
*{box-sizing:border-box}body{background:var(--bg);color:var(--ink);margin:0;font:14px/1.55 system-ui,"Noto Sans CJK SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
body>header{background:#101a27;border-bottom:1px solid var(--border)}.wrap{max-width:1680px;margin:auto;padding:0 clamp(12px,2vw,36px)}
header .wrap,.row,.bar,.hud,.controls,.toggles{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header .wrap{padding-block:15px;gap:16px}.right{margin-left:auto}.brand{font:700 11px var(--mono);color:var(--mint);letter-spacing:2px}
h1,h2,p{margin:0}h1{font-size:21px;line-height:1.35;letter-spacing:.05em}h2{font-size:15px;letter-spacing:.015em;font-weight:650}
code,.num,b{font-family:var(--mono);font-weight:600}small,.muted,summary{color:var(--muted);font-size:12px}
.mint{color:var(--mint)}.gold{color:var(--gold)}.red{color:var(--red)}.blue{color:var(--blue)}
#run{font:13px var(--mono);overflow-wrap:anywhere}.tag{border:1px solid var(--border);border-radius:6px;padding:5px 9px;background:#152434}
#legacy:empty{display:none}#legacy{padding:4px 8px;color:var(--gold);font:13px var(--mono);background:#403322;border-radius:5px}
.note{padding:13px 0;font-size:13px;color:#adbed2}.note:before{content:"◉";color:var(--mint);margin-right:9px}
main{display:grid;grid-template-columns:minmax(0,1.77fr) minmax(427px,1fr);gap:15px;align-items:start;padding-bottom:30px}
section{border:1px solid var(--border);border-radius:13px;background:var(--card);min-width:0;overflow:hidden}
.left,aside{display:grid;gap:15px;min-width:0}.card{padding:15px 17px}.card h2{padding-bottom:12px;border-bottom:1px solid var(--border);margin-bottom:12px}
button,input,summary{cursor:pointer}button{color:#c4d4e9;font:600 13px system-ui;border:1px solid #33465b;background:#172636;border-radius:6px;padding:6px 10px}
button:hover,button:focus-visible{color:white;border-color:var(--mint)}button.on,#play{color:#072521;background:var(--mint);border-color:transparent}
button:focus-visible,input:focus-visible,summary:focus-visible{outline:2px solid var(--gold)}
.hud{justify-content:space-between;padding:12px 16px}.hud strong{font-size:16px}.hud b{font-size:22px}.hud>div{display:flex;gap:10px;align-items:center}
#map{display:block;width:100%;aspect-ratio:28/15;background:#0b1522;border-block:1px solid var(--border)}
.player{padding:12px 16px 16px}.toggles{gap:14px;font-size:12px;color:#b2c4d9}.toggles label{white-space:nowrap}
input{accent-color:var(--mint);vertical-align:middle;margin:0 4px 1px 0}#seek{width:100%;margin:10px 0;display:block}
.controls{gap:6px}.rates{display:flex;gap:4px;margin-left:auto}.rates button{padding:6px 9px;font-family:var(--mono)}
#play{min-width:94px}#clock{font:600 14px var(--mono);margin-left:6px}
#timeline{display:grid;gap:4px;margin-top:9px}#timeline button{font:600 11px var(--mono);padding:5px 0;min-width:0;border:1px solid transparent;border-radius:4px}
#timeline .current{border-color:white;box-shadow:0 0 0 1px white}#timeline button:hover{filter:brightness(1.35)}
.grid{display:grid;gap:8px}.stats{grid-template-columns:repeat(3,1fr)}.stats>div{background:#162536;border-radius:7px;padding:7px 10px}
.stats b{display:block;font-size:18px}.line{display:flex;justify-content:space-between;align-items:center;gap:7px;margin:6px 0;flex-wrap:wrap;font-size:13px}
.line span{color:var(--muted)}.line code{font-size:12px}.cards{grid-template-columns:repeat(2,1fr);margin:10px 0}
.meter{height:5px;background:#243649;border-radius:5px;overflow:hidden}.meter i{display:block;height:100%;background:var(--mint);border-radius:5px}
summary{margin-top:9px}summary:hover{color:var(--mint)}.scroll{max-height:244px;overflow:auto;padding-right:6px}
#vector .line{font:12px var(--mono)}#mask{grid-template-columns:repeat(6,1fr);gap:6px;margin:9px 0}
#mask b{padding:4px;text-align:center;font-size:12px;border-radius:5px;border:1px solid #215549;color:#86ecca;background:#12352f}
#mask .off{background:#1c2837;border-color:#2c3a4a;color:#8799ae;text-decoration:line-through}#mask .fallback{color:var(--gold);background:#483827;border-color:#7a5932}
#reasons{font:12px/1.7 var(--mono);color:#a8bbcf;overflow-wrap:anywhere}.bar{display:grid;grid-template-columns:38px minmax(0,1fr) 67px;gap:8px;font:13px var(--mono);padding:4px 6px;border-radius:5px}
.bar .meter{height:8px}.bar .meter i{background:#5aa3ed}.bar strong{text-align:right;font-weight:500}.bar.chosen{color:var(--mint);background:#12352f}.chosen .meter i{background:var(--mint)}.bar.disabled{color:#778ba1}
#feedback{grid-template-columns:repeat(3,1fr)}#feedback b{font-size:15px;overflow-wrap:anywhere}#feedback small{display:block}
.reward{grid-column:1/-1}.returns{grid-template-columns:1.22fr 1fr 1fr;gap:23px}#chart{width:100%;height:192px;display:block;cursor:pointer}
.terms .line{font:12px var(--mono);margin:5px 0;overflow-wrap:anywhere}.terms .line span{color:#bacbe0}
.terms p{margin-bottom:9px}.terms p b{float:right}#error{background:#7f252b}
@media(max-width:1100px){main{grid-template-columns:minmax(0,1.45fr) minmax(374px,1fr);gap:10px}.card{padding:13px}.controls{gap:4px}.returns{grid-template-columns:1fr 1fr}.curve{grid-column:1/-1}.rates button{padding:6px}}
@media(max-width:900px){main{grid-template-columns:100%}#run{margin:0}.wrap{max-width:780px}.brand{font-size:10px}.note{font-size:12px}.hud strong,.hud b{font-size:14px}.hud{gap:4px;padding:10px}#feedback{grid-template-columns:1fr 1fr}}
@media(max-width:600px){.returns{grid-template-columns:1fr}.stats b{font-size:15px}h2{font-size:14px}.hud small{display:none}.stats>div{padding:6px}.rates{margin:4px 0}.toggles{gap:7px}.hud>div{gap:5px}.player{padding:10px}.card{padding:12px}header .wrap{gap:8px}.line{font-size:12px}}
</style>
<header><div class="wrap">
<svg width="42" height="42" viewBox="0 0 42 42" fill="none" stroke="#59e2bd" stroke-width="2.3"><path d="M3 15V5h10m16 0h10v10M3 27v10h10m16 0h10V27"/><circle cx="21" cy="21" r="11"/><path d="M21 3v10m0 16v10M3 21h10m16 0h10"/><circle cx="21" cy="21" r="3" fill="#59e2bd"/></svg>
<div><div class="brand">RMUC 2027 &nbsp; / &nbsp; SENTRY 07</div><h1>哨兵决策回放</h1></div>
<div id="legacy">__LEGACY__</div><div class="right row" id="run"></div></div></header>
<div class="wrap"><p class="note">左侧地图含全场复盘视角，右侧策略输入严格仅使用哨兵授权观测</p>
<p id="error" role="alert"></p><main>
<div class="left"><section>
<div class="hud"><div id="red" class="red"></div><div><small>控制积分</small><code id="tick"></code></div><div id="blue" class="blue"></div></div>
<canvas id="map" width="1680" height="900" aria-label="28 × 15 米全场俯视图"></canvas>
<div class="player">
<div class="toggles"><label><input id="showPoints" type="checkbox" checked>动作点</label><label><input id="showTrail" type="checkbox" checked>轨迹</label><label><input id="showShots" type="checkbox" checked>射击</label><span class="right" id="telemetry"></span></div>
<input type="range" id="seek" aria-label="物理帧" min="0" value="0">
<div class="controls"><button id="prev" aria-label="上一步">◀</button><button id="play">▶ 播放</button><button id="next" aria-label="下一步">▶</button><span id="clock"></span>
<div class="rates"><button>0.5x</button><button class="on">1x</button><button>2x</button><button>4x</button></div></div>
<div class="row" style="margin-top:15px"><b id="step" class="mint"></b><small>决策时间轴 · 点击跳转</small><small class="right">空格 播放 / 暂停　← → 切步</small></div><div id="timeline"></div>
</div></section>
<section class="card"><h2>4. 动作执行反馈 (Execution Feedback)</h2><div class="grid" id="feedback"></div></section></div>
<aside>
<section class="card"><h2>1. 环境授权观测 (Authorized Observation)</h2>
<div id="observation"></div><details><summary id="vectorTitle">查看 51 维授权特征</summary><div id="vector" class="scroll"></div></details></section>
<section class="card"><h2>2. 软件规则约束 (Action Mask & Reasons)</h2>
<div id="legal"></div><div class="grid" id="mask"></div><div id="reasons"></div></section>
<section class="card"><h2>3. 模型输出概率分布 π(a|s)</h2>
<div class="line" id="entropy"></div><div id="probs"></div></section></aside>
<section class="card reward"><h2>5. 双轨奖励结算 (Official V1.0 & Shaped Reward)</h2>
<div class="grid returns"><div class="curve"><div class="line" id="scores"></div><canvas id="chart" aria-label="双轨累计奖励"></canvas><small>横轴为决策步，点击曲线可跳转。结算值对应整个 5 秒窗口。</small></div>
<div id="official" class="terms"></div><div id="shaped" class="terms"></div></div></section></main></div>
<script id="replay-data" type="application/octet-stream">__REPLAY__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
async function load(){
  const bytes=Uint8Array.from(atob($('replay-data').textContent), c=>c.charCodeAt(0));
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  start(await new Response(stream).json());
}
function start({trace,field,frames}){
  const {meta,actions,steps,action_points:points}=trace, team=meta.team;
  const color={red:'#ff7281',blue:'#60b6ff',null:'#7795ab'}, mint='#59e2bd', gold='#ffcd70', ink='#0c1724';
  const fmt=(v,n=2)=>v.toFixed(n), pct=v=>fmt(v*100,1)+'%', signed=x=>(x>=0?'+':'')+fmt(x,3);
  const line=(k,v)=>`<div class="line"><span>${k}</span><code>${v}</code></div>`;
  const stat=(k,v)=>`<div><small>${k}</small><b>${v}</b></div>`;
  const meter=(v,c=mint)=>`<div class="meter"><i style="width:${100*v}%;background:${c}"></i></div>`;
  const teamName={red:'红方',blue:'蓝方'}, states={'1':'己方满控','0.5':'己方临控','-1':'对方控制','0':'未知'};
  const sentry=f=>f.robots.find(r=>r.id===team+'-7');
  const last=frames.length-1, duration=frames[last].time_s;
  const first=steps.map(d=>frames.findIndex(f=>f.step_index===d.step_index));
  let index=0, step=-1, playing=false, rate=1, cursor=0, previousTime=0;
  for(const text of [teamName[team]+' · 7',meta.model||meta.policy,meta.input_dim+'D', 'SEED '+meta.seed,meta.stochastic?'采样':'确定性']){
    let el=document.createElement("span");el.className="tag";el.textContent=text;$('run').append(el);
  }
  if(meta.input_dim===45)$('vectorTitle').textContent='查看 51 维授权特征 · 旧模型仅使用前 45 维';
  const map=$('map'),ctx=map.getContext('2d'),scale=map.width/28;
  const X=x=>x*scale, Y=y=>(15-y)*scale;
  const fixed=document.createElement('canvas');fixed.width=map.width;fixed.height=map.height;
  const bg=fixed.getContext('2d');
  function paint(c,fill,stroke,width=1.6){
    if(fill){c.fillStyle=fill;c.fill()}
    if(stroke){c.lineWidth=width;c.strokeStyle=stroke;c.stroke()}
  }
  function polygon(c,points,fill,stroke,width){
    c.beginPath();for(const [x,y] of points)c.lineTo(X(x),Y(y));c.closePath();paint(c,fill,stroke,width);
  }
  function disc(c,x,y,r,fill,stroke,width){
    c.beginPath();c.arc(x,y,r,0,2*Math.PI);paint(c,fill,stroke,width);
  }
  function segment(c,x,y,u,v,col,lw=2){
    c.beginPath();c.moveTo(x,y);c.lineTo(u,v);paint(c,null,col,lw);
  }
  function text(c,v,x,y,fg,size=20){
    c.fillStyle=fg;c.font='bold '+size+'px monospace';c.textAlign='center';c.textBaseline='middle';c.fillText(v,x,y);
  }
  function badge(v,x,y,fg,bg=ink,size=21){
    let w=v.length*size*.62+16,h=size+10;
    x=Math.max(w/2+2,Math.min(map.width-w/2-2,x));y=Math.max(h/2+2,Math.min(map.height-h/2-2,y));
    ctx.fillStyle=bg;ctx.fillRect(x-w/2,y-h/2,w,h);text(ctx,v,x,y,fg,size);
  }
  function hp(x,y,w,v,col){
    ctx.fillStyle='#07101d';ctx.fillRect(x-w/2-2,y-2,w+4,10);
    ctx.fillStyle=col;ctx.fillRect(x-w/2,y,w*Math.min(1,Math.max(0,v)),6);
  }
  bg.fillStyle='#0b1623';bg.fillRect(0,0,map.width,map.height);
  for(let x=0;x<=28;x++)segment(bg,X(x),0,X(x),map.height,'#1b3041',1.4);
  for(let y=0;y<=15;y++)segment(bg,0,Y(y),map.width,Y(y),'#1b3041',1.4);
  for(const p of field.terrain)polygon(bg,p,'#1e3445','#36566b',1.8);
  for(const z of field.zones){
    const c=color[z.owner],alpha=z.owner?'36':'18',edge=z.owner?'aa':'42';
    if(z.polygon)polygon(bg,z.polygon,c+alpha,c+edge,2);
    else disc(bg,X(z.x),Y(z.y),X(z.radius),c+alpha,c+edge,2);
  }
  for(const p of field.obstacles)polygon(bg,p,'#53687c','#7890a6',1.4);
  bg.setLineDash([8,11]);segment(bg,X(14),0,X(14),map.height,'#cfe5ff45');bg.setLineDash([]);
  for(let x=4;x<28;x+=4)text(bg,x,X(x),map.height-17,'#8ca5b9',18);
  for(let y=3;y<15;y+=3)text(bg,y,17,Y(y),'#8ca5b9',18);
  text(bg,'28 × 15 m',map.width-74,map.height-20,'#9db6cb',20);
  function building(f,side,kind){
    const [x0,y0]=field[kind][side], x=X(x0), y=Y(y0), b=f[kind][side],base=kind==='bases';
    const col=color[side],p=f.positions[side+'_outpost'];
    if(base){ctx.fillStyle=ink;ctx.fillRect(x-28,y-28,56,56);ctx.strokeStyle=col;ctx.lineWidth=4;ctx.strokeRect(x-28,y-28,56,56)}
    else{
      disc(ctx,x,y,28,ink,color[p.controller]||'#8da4bb',5);
      ctx.beginPath();ctx.arc(x,y,36,-Math.PI/2,Math.PI*(2*p.progress/5-.5));paint(ctx,null,gold,6);
    }
    text(ctx,base?'B':'O',x,y,col,25);
    const s=base?1:(side==='red'?-1:1);
    hp(x,y+s*42-3,86,b.hp/b.max_hp,col);
    badge(Math.round(b.hp).toString(),x,y+s*65,'#e3ebf3',ink,18);
  }
  function robot(r,own){
    const x=X(r.x),y=Y(r.y),c=color[r.team],radius=own?28:21;
    ctx.save();if(!r.alive)ctx.globalAlpha=.45;
    if(own)disc(ctx,x,y,radius+7,null,gold,4);
    segment(ctx,x,y,x+Math.cos(r.yaw)*(radius+18),y-Math.sin(r.yaw)*(radius+18),c,6);
    disc(ctx,x,y,radius,c,ink,3);
    text(ctx,r.alive?r.slot:'×',x,y,ink,own?34:27);
    if(r.max_hp)hp(x,y-radius-13,own?68:50,r.hp/r.max_hp,c);
    if(r.slot===7){
      const v=[r.alive?(r.posture||'').toUpperCase():'DOWN',r.weak?'WEAK':'',r.invulnerable?'SHIELD':''].filter(Boolean).join(' ');
      badge(v,x,y+(y>map.height-70?-1.3:1)*(radius+25),own?gold:c,'#09111def',19);
    }
    ctx.restore();
  }
  function draw(f,d){
    ctx.drawImage(fixed,0,0);
    const me=sentry(f),x=X(me.x),y=Y(me.y);
    for(const side of ['red','blue']){
      const p=f.positions[side+'_outpost'];
      const status=(teamName[p.controller]||'未知')+(p.control==='full'?'满控':'临控');
      $(side).innerHTML=`<strong>${teamName[side]}</strong><b>${fmt(f.control[side],1)}</b><small>前哨 · ${status}</small>`;
      building(f,side,'bases');building(f,side,'outposts');
    }
    if($('showTrail').checked){
      ctx.beginPath();let contact=false;
      for(let i=0;i<=index;i++){
        const r=sentry(frames[i]);
        if(r.alive){if(contact)ctx.lineTo(X(r.x),Y(r.y));else ctx.moveTo(X(r.x),Y(r.y))}
        contact=r.alive;
      }
      paint(ctx,null,gold+'b9',5);
    }
    if($('showPoints').checked){
      if(d.target && d.command!=='NO_COMMAND'){
        ctx.setLineDash([13,10]);segment(ctx,x,y,X(d.target[0]),Y(d.target[1]),gold,3.4);ctx.setLineDash([]);
      }
      for(const [key,[u,v]] of Object.entries(points)){
        const [dx,dy]=field.offsets[key],active=key===d.command,c=active?gold:'#d5e4f1';
        segment(ctx,X(u),Y(v),X(u+dx),Y(v+dy),c,1.6);
        disc(ctx,X(u),Y(v),active?10:5,c,ink,2);
        if(active)disc(ctx,X(u),Y(v),18,null,c,3);
        badge(key,X(u+dx),Y(v+dy),active?ink:c,active?gold:'#0a1624e8',23);
      }
    }
    if($('showShots').checked)for(const e of f.shots){
      const x=X(e.x),y=Y(e.y),dx=Math.cos(e.angle)*150,dy=-Math.sin(e.angle)*150;
      const grad=ctx.createLinearGradient(x,y,x+dx,y+dy);
      grad.addColorStop(0,'#fff9d5');grad.addColorStop(.25,color[e.team]);grad.addColorStop(1,color[e.team]+'00');
      segment(ctx,x,y,x+dx,y+dy,grad,4);disc(ctx,x,y,4,gold);
    }
    for(const r of f.robots)if(r!==me)robot(r,false);
    robot(me,true);
    $('tick').textContent='T '+f.tick;
    $('telemetry').textContent='7 号 · HP '+Math.round(me.hp)+' · 余弹 '+me.ammo+' · 热量 '+fmt(me.heat,0);
  }
  function panel(d){
    const a=d.authorized,e=a.nearest_enemy, key=actions[d.action_index];
    let nearest=e?fmt(e.distance_m,1)+' m · HP '+(e.max_hp?fmt(e.hp,0)+' / '+e.max_hp:'—'):'未发现';
    const flags=[a.weak?'WEAK':'',a.invulnerable?'SHIELD':''].filter(Boolean);
    $('observation').innerHTML=`<div class="grid stats">${
      stat('生命值',pct(a.hp_ratio))+stat('弹药',a.ammo)+stat('热量',fmt(a.heat,0)+' / '+a.max_heat)}</div>`
      +line('窗口起点 · '+fmt(d.time_s,2)+' s','XY '+a.xy.map(k=>fmt(k,3)).join(' / '))
      +line('状态 · 5 s 血量变化',(a.hp<=0?'DOWN':flags.join(' ')||'正常')+' · '+(a.delta_hp_5s===null?'—':signed(a.delta_hp_5s)))
      +line('可见敌人 '+a.visible_enemies+' · 最近',nearest)
      +line('在途任务',a.in_flight?a.in_flight+' · '+fmt(a.task_elapsed_s,1)+' s':'无')
      +'<div class="grid cards">'+['own','enemy'].map((side,i)=>{
        const p=a.outposts[side];
        return `<div><small>${i?'敌方':'己方'}前哨 · ${states[p.state]}</small>${meter(p.progress_s/5,gold)}
          <small>${fmt(p.progress_s,1)} / 5 s · ${p.ally_cover?'友方补位':'无补位'}</small></div>`;
      }).join('')+'</div>'
      +Object.entries(a.allies).map(([k,r])=>line('友方 '+k+' 号 · '+(r.alive?pct(r.hp/r.max_hp):'阵亡'),'XY '+r.xy.map(x=>fmt(x,3)).join(' / '))).join('');
    $('vector').innerHTML=trace.feature_names.map((name,i)=>line(i+' '+name,fmt(d.obs[i],6))).join('');
    const raw=d.raw_mask.filter(Boolean).length;
    $('legal').innerHTML=`<small>规则可用 <b class="mint">${raw} / 12</b>　策略掩码 <b>${d.wrapper_mask.filter(Boolean).length} / 12</b>　${raw?'划线表示禁用':'兜底索引 · 不下发指令'}</small>`;
    $('mask').innerHTML=actions.map((k,i)=>`<b class="${d.raw_mask[i]?'':d.wrapper_mask[i]?'fallback':'off'}">${k}</b>`).join('');
    const reasons=new Map();
    for(const k of actions)for(const why of d.reasons[k])reasons.set(why,[...(reasons.get(why)||[]),k]);
    $('reasons').innerHTML=[...reasons].map(([why,keys])=>`<div>${keys.join(' ')} · ${why}</div>`).join('');
    $('entropy').innerHTML=`<span>策略熵 <b>${fmt(d.entropy,4)} nat</b></span><b class="mint">${key}　${pct(d.probs[d.action_index])}</b>`;
    $('probs').innerHTML=actions.map((k,i)=>`<div class="bar ${key===k?'chosen':d.wrapper_mask[i]?'':'disabled'}"
      title="${d.probs[i]}"><b>${k}</b>${meter(d.probs[i],key===k?mint:'#5aa3ed')}<strong>${fmt(100*d.probs[i],2)}%</strong></div>`).join('');
    $('feedback').innerHTML=stat('高层选择',d.selected)+stat('执行指令',d.command)+stat('执行状态',d.result)
      +stat('选择目标 · m',d.target?d.target.map(x=>fmt(x)).join(', '):'—')
      +stat('窗口 · tick',d.tick+' → '+d.end_tick)+stat('执行原因',d.reason||'—')
      +stat('实际射击',d.shots+' 发')+stat('窗口姿态',d.postures.join(' / '))+stat('窗口末状态',d.end_alive?'存活':'阵亡');
    $('scores').innerHTML=`<b class="mint">累计 V1.0　${signed(d.cumulative_v1)}</b><b class="gold">累计 Shaped　${signed(d.cumulative_shaped)}</b>`;
    const terms=(title,total,items)=>`<p>${title}<b>${signed(total)}</b></p>`+Object.entries(items).map(([k,v])=>line(k,signed(v))).join('');
    $('official').innerHTML=terms('当前步 · V1.0',d.reward_v1,d.components);
    $('shaped').innerHTML=terms('当前步 · Shaped',d.shaped_reward,d.shaped_terms);
    $('step').textContent='STEP '+(step+1)+' / '+steps.length;
    for(const [i,button] of [...$('timeline').children].entries())button.classList.toggle('current',i===step);
    plot();
  }
  function plot(){
    const el=$('chart'),c=el.getContext('2d'),W=el.clientWidth,H=el.clientHeight;
    el.width=W*2;el.height=H*2;c.scale(2,2);
    const series=['cumulative_v1','cumulative_shaped'].map(k=>[0,...steps.map(d=>d[k])]);
    const hi=Math.max(1,...series.flat()),lo=Math.min(0,...series.flat());
    const u=i=>45+(W-59)*i/steps.length,v=y=>12+(H-37)*(hi-y)/(hi-lo);
    for(let i=0;i<5;i++){
      let z=lo+(hi-lo)*i/4;
      segment(c,42,v(z),W-10,v(z),'#293b4e',1);text(c,fmt(z,1),20,v(z),'#9fb3c6',11);
    }
    for(let i=0;i<=steps.length;i++)if(i===steps.length||i%Math.ceil(steps.length/6)===0&&i<steps.length-.5)
      text(c,i,u(i),H-9,'#9fb3c6',11);
    segment(c,u(step+1),8,u(step+1),H-24,'#dbe6f2',1);
    series.forEach((values,j)=>{
      const col=j?gold:mint;
      for(let i=1;i<values.length;i++)
        segment(c,u(i-1),v(values[i-1]),u(i),v(values[i]),col+(i<=step+1?'':'42'),2.4);
      disc(c,u(step+1),v(values[step+1]),4,col,ink,1.3);
    });
  }
  function render(i){
    index=i;const f=frames[i];$('seek').value=i;
    if(step!==f.step_index){step=f.step_index;panel(steps[step])}
    $('clock').textContent=fmt(f.time_s,2)+' / '+fmt(duration,1)+' s';
    draw(f,steps[step]);
  }
  function pause(){playing=false;$('play').textContent='▶ 播放'}
  function seek(i){render(i);cursor=frames[i].time_s;previousTime=performance.now()}
  function jump(i){seek(first[Math.max(0,Math.min(steps.length-1,i))])}
  function update(now){
    if(!playing)return;
    cursor+=Math.max(0,now-previousTime)*rate/1000;previousTime=now;
    let i=index;
    while(i<last&&frames[i+1].time_s<=cursor)i++;
    if(i!==index)render(i);
    if(index===last)pause();else requestAnimationFrame(update);
  }
  $('play').onclick=()=>{
    if(playing){pause();return}
    if(index===last)seek(0);
    previousTime=performance.now();playing=true;$('play').textContent='Ⅱ 暂停';requestAnimationFrame(update);
  };
  $('prev').onclick=()=>jump(step-1);$('next').onclick=()=>jump(step+1);
  $('seek').max=last;$('seek').oninput=e=>seek(+e.target.value);
  $('chart').onclick=e=>jump(Math.round((e.offsetX-45)/($('chart').clientWidth-59)*steps.length)-1);
  for(const el of document.querySelectorAll('.rates button'))el.onclick=()=>{
    rate=parseFloat(el.textContent);for(const b of el.parentNode.children)b.classList.toggle('on',b===el);
  };
  for(const el of document.querySelectorAll('.toggles input'))el.onchange=()=>render(index);
  window.addEventListener('keydown',e=>{
    if(e.target.tagName==='INPUT'||(e.code==='Space'&&e.target.tagName==='BUTTON'))return;
    if(e.code==='Space')$('play').click();else if(e.key==='ArrowLeft')jump(step-1);
    else if(e.key==='ArrowRight')jump(step+1);else return;
    e.preventDefault();
  });
  const palettes={A:['#532c3b','#ffb3bd'],D:['#1c3d62','#a5d5ff'],R:['#164939','#89f6bd'],M:['#3d3563','#d7c8ff'],N:['#344354','#d8e6f3']};
  steps.forEach((d,i)=>{
    const b=document.createElement('button'),[bg,fg]=palettes[d.selected[0]];
    b.textContent=d.selected==='NO_COMMAND'?'—':d.selected;
    b.title=`${i+1} · ${fmt(d.time_s,2)} s · ${d.selected} · ${d.result}`;
    b.style.background=bg;b.style.color=fg;b.onclick=()=>jump(i);$('timeline').append(b);
  });
  function layout(){
    const w=$('timeline').clientWidth,n=Math.min(steps.length,Math.max(1,Math.floor(w/42)));
    $('timeline').style.gridTemplateColumns='repeat('+n+',1fr)';plot();
  }
  seek(0);layout();window.addEventListener('resize',layout);
}
load().catch(e=>{$('error').textContent='回放加载失败，请使用支持 DecompressionStream 的新版浏览器。 '+e;console.error(e)});
</script></html>"""

def render(out, trace, frames):
    arena = field(trace["meta"]["team"])
    data = json.dumps(dict(trace=trace, field=arena, frames=frames), separators=(",",":"),
                      ensure_ascii=False, allow_nan=False).encode()
    payload = base64.b64encode(gzip.compress(data, compresslevel=5, mtime=0)).decode()
    warning = LEGACY if trace["meta"]["checkpoint"] == LEGACY else ""
    page = HTML.replace("__LEGACY__", warning).replace("__REPLAY__", payload)
    (out/FILES[0]).write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    (out/FILES[1]).write_text(page, encoding="utf8")
    plot_summary(out/FILES[2], trace, frames, arena)
    print("export", out, *(f"{k}={(out/k).stat().st_size}B" for k in FILES), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--model", type=Path)
    group.add_argument("--policy", choices=("heuristic","masked_random","untrained"), default="heuristic")
    p.add_argument("--allow-legacy-45", action="store_true")
    p.add_argument("--team", choices=TEAMS, default="red")
    p.add_argument("--seed", type=int, default=10001)
    p.add_argument("--duration", type=int, default=180)
    p.add_argument("--stochastic", action="store_true")
    p.add_argument("--sample-every-ticks", type=int, default=2)
    p.add_argument("--output-dir", type=Path, default=ROOT/"runs/demo_sentry")
    p.add_argument("--open", action="store_true")
    a = p.parse_args(argv)
    if a.sample_every_ticks < 1:
        p.error("--sample-every-ticks must be positive")
    gc.set_threshold(50000)
    out = output_path(a.output_dir)
    for name in FILES:
        dest = out/name
        if dest.is_symlink() or (dest.exists() and (not dest.is_file() or dest.stat().st_nlink > 1)):
            raise ValueError(f"Refusing linked or non-regular output {dest}")
    trace, frames = episode(a)
    render(out, trace, frames)
    if a.open:
        import webbrowser
        webbrowser.open((out/FILES[1]).as_uri())


if __name__ == "__main__":
    main()
