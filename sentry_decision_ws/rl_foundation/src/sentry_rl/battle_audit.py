"""Validate a recorded Battle episode and summarize the acceptance evidence."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

from rmuc_arena.engine import DT, MATCH_DURATION, arena_map

from .observation import Status
from .recording import EpisodeRecorder, data_views


def _read(directory: Path, name: str) -> dict:
    return json.loads((directory / name).read_text(encoding="utf-8"))


def _value_summary(values: list) -> dict:
    return {"first": values[0], "last": values[-1], "min": min(values), "max": max(values),
            "changed": sum(a != b for a, b in zip(values, values[1:]))}


def audit(directory: Path) -> dict:
    report = EpisodeRecorder.validate(directory)
    if not report.complete or report.manifest["backend"] != "native_battle":
        raise ValueError(f"complete native_battle evidence required: {report.problems}")
    battle = _read(directory, "battle-summary.json")
    team, slot = (report.manifest["run"][key] for key in ("team", "slot"))
    final = report.summary["outcome"]
    ground_truth = [row["payload"] for row in report.diagnostics if row["kind"] == "arena_ground_truth"]
    if not ground_truth or any(sample["battle_id"] != battle["battle_id"] for sample in ground_truth):
        raise ValueError("missing or misattributed spectator records")
    frames = [sample["diagnostic"] for sample in ground_truth]
    ticks = [frame["tick"] for frame in frames]
    expected_ticks = list(range(final["tick"] + 1))
    if battle["interrupted"] and len(ticks) >= 2 and ticks[-1] == ticks[-2]:
        ticks = ticks[:-1]
    if (ticks != expected_ticks or frames[0]["phase"] != "ready" or frames[-1]["phase"] != "finished"
            or not all(math.isclose(frame["sim_seconds"], frame["tick"] * DT, abs_tol=1e-7) for frame in frames)
            or frames[-1]["reason"] != battle["result"]["reason"]
            or frames[-1]["winner"] != battle["result"]["winner"]):
        raise ValueError("Battle phase, tick or native terminal result is inconsistent")
    if battle["diagnostic_records"] != len(frames) or not (battle["resources_reaped"] and final["reaped"]):
        raise ValueError("incomplete spectator log or unconfirmed process cleanup")

    identity, = (row["payload"] for row in report.rows if row["kind"] == "battle_identity")
    if identity["battle_id"] != battle["battle_id"] or not all(worker["alive"] for worker in identity["workers"]):
        raise ValueError("missing shared Battle worker identity")
    if any(row["kind"] == "arena_ground_truth" for row in report.rows):
        raise ValueError("spectator payload is present in the authorized event stream")
    try:
        data_views(report)
    except ValueError:
        pass
    else:
        raise ValueError("Battle evidence was accepted as training input")

    positions = {}
    robot_distance = Counter()
    previous = {}
    building_hp = {}
    control_degree = {}
    native_events = Counter()
    skipped_jumps = 0
    for frame in frames:
        for robot in frame["robots"]:
            ident = robot["entity_id"]
            point = robot["position"] if robot["alive"] else None
            if point and previous.get(ident):
                distance = math.dist(point, previous[ident])
                # Sample discontinuities such as respawn are not driven travel.
                if distance <= .75:
                    robot_distance[ident] += distance
                else:
                    skipped_jumps += 1
            previous[ident] = point
            if (robot["team"], robot["slot"]) == (team, slot):
                positions[frame["tick"]] = robot["position"]
        for building in frame["structures"]:
            if building["hp"] is not None:
                building_hp.setdefault(building["structure_id"], []).append(building["hp"])
        for side in frame["teams"]:
            if side["control_degree"] is not None:
                control_degree.setdefault(side["team"], []).append(side["control_degree"])
        native_events.update(event["kind"] for event in frame["events"])

    all_observations = [row["payload"] for row in report.rows if row["kind"] == "observation"]
    fields = all_observations[0]["model_facts"]
    if any((row["team"], row["slot"]) != (team, slot) for row in all_observations):
        raise ValueError("authorized observation changed controlled scope")
    if set(row["tick"] for row in all_observations) != set(expected_ticks):
        raise ValueError("authorized observation is missing one or more Battle ticks")
    comparison = Counter(row["result"] for sample in ground_truth for row in sample["comparison"])
    mismatch_keys = Counter(row["key"] for sample in ground_truth for row in sample["comparison"]
                            if row["result"] == "MISMATCH")
    arena = arena_map(report.manifest["run"]["map_name"])
    arrival_errors = []
    targets = Counter()
    feedback = [row["payload"] for row in report.rows if row["kind"] == "feedback"]
    decisions = [row["payload"] for row in report.rows if row["kind"] == "validation_selection"]
    decision_targets = {decision["command_id"]: decision["target_key"] for decision in decisions}
    for event in feedback:
        if event["state"] != "SUCCEEDED" or event["reason"] != "measured_arrival":
            continue
        pose = dict(event["evidence_ref"])["pose"]
        point = (arena["width"] - pose[0], arena["height"] - pose[1])
        arrival_errors.append(math.dist(point, positions[event["tick"]]))
        targets[decision_targets[event["command_id"]]] += 1

    controlled_id = slot + (100 if team == "blue" else 0)
    return {
        "battle_id": battle["battle_id"], "episode_id": report.manifest["episode_id"],
        "official_duration": report.manifest["run"]["duration"] == MATCH_DURATION,
        "natural_terminal": not battle["interrupted"] and battle["result"]["reason"] != "stopped",
        "native_ticks": final["tick"], "simulation_seconds": frames[-1]["sim_seconds"],
        "wall_seconds": battle["wall_seconds"], "winner": battle["result"]["winner"],
        "end_reason": battle["result"]["reason"], "workers": battle["workers"],
        "resources_reaped": battle["resources_reaped"], "spectator_frames": len(frames),
        "authorized_observations": len(all_observations), "model_slots": len(fields),
        "sentry_0x020d_slots": sum(fact["key"].startswith("data.sentry.") for fact in fields),
        "firing_statuses": sorted({Status(fact["status"]).name for row in all_observations
                                  for fact in row["model_facts"] if fact["key"] == "data.is_firing"}),
        "comparison_results": dict(comparison), "mismatch_keys": dict(mismatch_keys),
        "controlled_id": controlled_id, "driven_distance_m": robot_distance[controlled_id],
        "robot_distance_m": dict(robot_distance), "skipped_position_discontinuities": skipped_jumps,
        "successful_targets": dict(targets), "max_arrival_disagreement_m": max(arrival_errors, default=None),
        "decision_reasons": dict(Counter(row["reason"] for row in decisions)),
        "terminal_feedback": dict(Counter(f'{row["port"]}/{row["state"]}/{row["reason"]}' for row in feedback
                                         if row["state"] in {"SUCCEEDED", "REJECTED", "FAILED", "CANCELLED", "TIMED_OUT"})),
        "structure_hp": {key: _value_summary(value) for key, value in building_hp.items()},
        "control_degree": {key: _value_summary(value) for key, value in control_degree.items()},
        "native_events": dict(native_events),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.episode), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError) as error:
        print(f"Battle evidence: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
