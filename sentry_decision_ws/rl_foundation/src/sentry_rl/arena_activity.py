"""Read-only Arena game timeline. Never a real-world signal or an expert label."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from rmuc_arena.runner import Battle
from .battle_backend import DEFAULT_SUBMISSION
from .engine import DT


class GameObserver:
    """A change of the scoped game's timestamp describes a completed frame only."""
    def __init__(self, team):
        if team not in ("red", "blue"):
            raise ValueError("unknown team")
        self.team = team
        self.previous = None

    def observe(self, view):
        tick = view["tick"]
        team = self.team
        if (view.get("team") != team or view.get("controlled_ids") != ["7"] or view.get("season") != "2027"
                or type(tick) is not int or tick < 0 or abs(view["time"]-tick*DT) > 1e-6
                or not math.isfinite(view["time"]) or self.previous and tick <= self.previous[0]):
            raise ValueError("foreign or non-monotonic game observation")
        own = [r for r in view["robots"] if r.get("id") == team+"-7"]
        row = dict(team=team, tick=tick, sim_s=view["time"], slot=7, fired_this_tick=None,
                   source="arena_scoped_timestamp", status="UNKNOWN", last_shot_time=None)
        if len(own) != 1 or own[0].get("slot") != 7 or own[0].get("team") != team:
            row["status"] = "INVALID"
        else:
            t = own[0].get("last_shot_time")
            if t is None:
                row["status"] = "UNAVAILABLE"
            elif (type(t) not in (int, float) or not math.isfinite(t) or t > view["time"]+1e-8
                  or self.previous and t < self.previous[1]):
                row["status"] = "INVALID"
            else:
                row["last_shot_time"] = t
                if self.previous is not None and tick == self.previous[0]+1:
                    changed = t > self.previous[1]
                    if changed and t < (tick-1)*DT-1e-8:
                        row["status"] = "INVALID"
                    else:
                        row.update(status="VALID", fired_this_tick=changed)
                self.previous = tick, t
                return row
        self.previous = None
        return row


def record(directory, duration, seed):
    directory.mkdir(parents=True, exist_ok=False)
    observers = [GameObserver(team) for team in ("red", "blue")]
    counts = {o.team: Counter() for o in observers}
    with Battle(DEFAULT_SUBMISSION, DEFAULT_SUBMISSION, seed=seed, duration=duration,
                map_name="rmuc2027", sandbox="trusted-local") as game, (directory/"timeline.jsonl").open("x") as out:
        while True:
            _, lines = game.match.observations([(o.team, [7]) for o in observers])
            for o, raw in zip(observers, lines, strict=True):
                row = o.observe(json.loads(raw))
                print(json.dumps(row, allow_nan=False), file=out)
                key = str(row["fired_this_tick"]) if row["status"] == "VALID" else row["status"]
                counts[o.team][key] += 1
                if row["fired_this_tick"]:
                    print(f"{row['sim_s']:7.2f}s  {o.team}-7  仿真本帧开火", flush=True)
            if game.match.status == "finished":
                break
            game.step()
        summary = dict(seed=seed, counts=counts, ticks=game.match.tick, reason=game.match.reason,
                       worker_errors=[p.errors for _, _, p in game.policies], source="native_battle_observer")
    summary["reaped"] = game.match.process.poll() is not None and all(
        p.process.poll() is not None for _, _, p in game.policies)
    (directory/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default=43, type=int)
    parser.add_argument("--duration", default=25, type=int)
    args = parser.parse_args()
    print(json.dumps(record(args.output, args.duration, args.seed)))
