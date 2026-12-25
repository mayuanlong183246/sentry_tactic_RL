"""Compare four native sentry replays in Arena coordinates without running a simulation."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, Polygon
import numpy as np

TITLES = ("Untrained Network (Step 0)", "Masked Random Baseline",
          "Tactical Heuristic Baseline", "Trained MaskablePPO (Best)")
NAVY, MUTED, TEAL = "#142e46", "#445f75", "#006e70"
COLORS = {"red": "#d84458", "blue": "#2878ce", None: "#8294a5"}


def read_demo(folder):
    trace = json.loads((folder/"demo_trace.json").read_text(encoding="utf8"))
    meta, steps = trace["meta"], trace["steps"]
    html = folder/"demo_replay.html"
    match = re.search(r'<script[^>]*id="replay-data"[^>]*>([^<]+)</script>', html.read_text()) if html.is_file() else None
    replay = json.loads(gzip.decompress(base64.b64decode(match[1]))) if match else {}
    if replay and replay["trace"] != trace:
        raise ValueError(f"Replay and trace differ in {folder}")
    frames, arena = replay.get("frames"), replay.get("field")
    if frames:
        bots = [next(b for b in f["robots"] if b["id"] == meta["team"]+"-7") for f in frames]
        xy = np.array([(b["x"], b["y"]) for b in bots])
        alive = np.array([b["alive"] for b in bots], bool)
        times = np.array([f["time_s"] for f in frames])
    else:
        # Decision coordinates are normalized and mirrored for red. Never substitute navigation targets.
        xy = np.array([s["authorized"]["xy"] for s in steps])
        xy = (1-xy if meta["team"] == "red" else xy) * (28, 15)
        alive = np.array([s["authorized"]["hp"] > 0 for s in steps])
        times = np.array([s["time_s"] for s in steps])
    if not arena:
        from sentry_rl_ppo.demo_sentry import field
        arena = json.loads(json.dumps(field(meta["team"])))  # Match replay JSON arrays.
    if not np.isfinite(xy).all() or not np.all(np.diff(times) > 0):
        raise ValueError(f"Invalid trajectory in {folder}")
    return trace, arena, xy, times, alive, "frames" if frames else "steps"


def panel(fig, left, bottom, title, data, norm):
    trace, field, xy, times, alive, source = data
    s = trace["summary"]
    w, h = .445, .336
    y = bottom+h
    fig.text(left, y+.048, title, color=NAVY, weight="bold", fontsize=14)
    fig.text(left+w, y+.048, f"Official V1: {s['reward_v1']:+.2f}   |   Shaped: {s['shaped_reward']:+.2f}",
             ha="right", color=TEAL, weight="bold", fontsize=10.5)
    entropy = np.mean([r["entropy"] for r in trace["steps"]])
    stats = (f"Arrivals (SUCCEEDED): {s['succeeded']}/{s['steps']}    |    Shots: {s['shots']}    |    "
             f"Mean Entropy H: {entropy:.2f} nat    |    Alive: {s['alive_ratio']:.0%}")
    fig.text(left, y+.021, stats, fontsize=10, color=MUTED)
    ax = fig.add_axes([left, bottom, w, h], facecolor="#f7fafc")
    ax.set(xlim=(0,28), ylim=(0,15), aspect="equal", xticks=range(0,29,4), yticks=range(0,16,3))
    ax.tick_params(labelsize=8, colors=MUTED, length=2)
    for spine in ax.spines.values():
        spine.set_color("#bcccd9")
    ax.add_collection(PolyCollection(field["terrain"], facecolor="#e6edf2", edgecolor="#d0dbe2", lw=.45))
    for z in field["zones"]:
        patch = Polygon(z["polygon"]) if z.get("polygon") else Circle((z["x"],z["y"]), z["radius"])
        patch.set(color=COLORS[z["owner"]], alpha=.19 if z["owner"] else .09)
        ax.add_patch(patch)
    ax.add_collection(PolyCollection(field["obstacles"], facecolor="#687e90", alpha=.68))
    for kind, marker in (("bases","s"), ("outposts","h")):
        for side, p in field[kind].items():
            ax.scatter(*p, s=74, c=COLORS[side], marker=marker, edgecolor="white", zorder=2)
    valid = alive[1:] & alive[:-1]
    segments = np.stack((xy[:-1], xy[1:]), axis=1)[valid]
    ax.add_collection(LineCollection(segments, colors="white", lw=5, capstyle="round", zorder=3))
    line = LineCollection(segments, array=times[1:][valid], norm=norm, cmap="viridis", lw=3.2, capstyle="round", zorder=4)
    ax.add_collection(line)
    for key, p in trace["action_points"].items():
        ax.scatter(*p, s=13, c=NAVY, zorder=5)
        ax.annotate(key, p, xytext=np.add(p,field["offsets"][key]), ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=.17", fc="white", ec="#c5cfd8", lw=.55),
                    arrowprops=dict(arrowstyle="-", color=NAVY, lw=.65), size=8, weight="bold", color=NAVY)
    for i, m, size, edge in ((0,"o",90,"white"), (-1,"*",220,NAVY)):
        ax.scatter(*xy[i], s=size, marker=m, color=line.cmap(norm(times[i])), edgecolor=edge, lw=1.1, zorder=7)
    if source == "steps":
        ax.text(.99,.02,"Decision samples only",transform=ax.transAxes,ha="right",color=MUTED,backgroundcolor="white")
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dirs", type=Path, nargs=4, required=True, metavar=("STEP0","RANDOM","RULE","BEST"))
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    data = [read_demo(d) for d in a.dirs]
    meta = [d[0]["meta"] for d in data]
    if len({(m["seed"], m["duration"], m["team"]) for m in meta}) != 1:
        parser.error("All four runs must use the same seed, duration and team")
    if (meta[0]["training_steps"] != 0 or meta[1]["policy"] != "masked_random"
            or meta[2]["policy"] != "heuristic" or not meta[3]["training_steps"]):
        parser.error("Expected step 0, masked random, heuristic, trained checkpoint in order")
    if any(d[0]["action_points"] != data[0][0]["action_points"] or d[1] != data[0][1] for d in data):
        parser.error("Inconsistent anchors or field geometry")
    m = meta[0]
    fig = plt.figure(figsize=(17.5,12.4), facecolor="white")
    fig.text(.04,.958,"RMUC 2027    /    Sentry trajectories",color=NAVY,weight="bold",fontsize=19)
    fig.text(.04,.931,f"{m['team'].upper()} 07     •     Seed {m['seed']}     •     {m['duration']} s     •     Arena coordinates (m)",
             color=MUTED,fontsize=11)
    for i, item in enumerate(data):
        line = panel(fig, .04+.49*(i%2), .51-.44*(i//2), TITLES[i], item, Normalize(0,m["duration"]))
    fig.text(.53,.965,"Elapsed time (s)      ●  Start      ★  Finish",color=MUTED,fontsize=10,weight="bold")
    bar = fig.colorbar(line, cax=fig.add_axes([.53,.944,.445,.011]),orientation="horizontal",ticks=np.linspace(0,m["duration"],7))
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=8,colors=MUTED,length=2)
    fig.text(.04,.015,"■  Base      ⬢  Outpost      •  Action anchor          Gaps in the path indicate time spent awaiting revival.",
             color=MUTED,fontsize=9)
    archive = Path(__file__).resolve().parent/"runs"
    if (a.output.suffix.lower() != ".png" or a.output.is_symlink()
            or any(a.output.resolve().is_relative_to(archive/run) for run in ("m3a_180s_seed42","m4_demo_smoke"))
            or (a.output.exists() and a.output.stat().st_nlink != 1)):
        parser.error("Choose a regular .png outside protected archives")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output, dpi=180)
    plt.close(fig)
    print(f"comparison seed={m['seed']} samples={[len(d[2]) for d in data]} sources={[d[5] for d in data]} {a.output}")


if __name__ == "__main__":
    main()
