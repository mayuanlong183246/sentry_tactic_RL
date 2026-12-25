"""Validate authorized V1 records, rebuild policy tensors and export reviewed labels."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

from . import policy_observation as po, reward_v1
from .decision import ACTIVE, ORDER, SOURCES, PERIOD, availability, mask_of, contract
from .execution import ActionRegistry, ExecutionManager, TERMINAL
from .observation import (FIELD_ORDER, SCHEMA_SHA256, OBSERVATION_VERSION, NORMALIZATION,
                          DEFINITIONS, FIELD_FRAME, SIMULATION_FIXTURE, Status)
from .recording import EpisodeRecorder

SPLITS = ("train", "validation", "test")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(report, registry):
    m = report.manifest
    require(report.complete, f"incomplete: {report.problems}")
    source = m["source"]
    require(source in SOURCES and m["backend"] in ("native_match", "native_battle"), "source")
    require(source != "human_expert" or (m["backend"] == "native_battle" and m["run"]["duration"] == 420),
            "invalid expert backend")
    external = m.get("external_source")
    require(external is None or (external == SIMULATION_FIXTURE and source in ("synthetic_fixture", "validation_policy")),
            "fixture label contamination")
    expected = dict(contract(source), schema=OBSERVATION_VERSION, schema_hash=SCHEMA_SHA256,
                    normalization=NORMALIZATION, action_revision=registry.revision, action_scope=registry.scope,
                    action_order=list(ORDER), field_order=list(FIELD_ORDER), external_source=external)
    require(all(m[k] == v for k, v in expected.items()), "contract mismatch")
    run, episode = m["run"], m["episode_id"]
    seen, used, cancelled = set(), set(), set()
    snapshots, intents, selections, displays, states = {}, {}, {}, {}, {}
    feedback, rows = [], []
    cursor, previous, active, stop = 0, None, None, None
    encoder = po.FeatureAdapter()
    latest = paused = resumed = None
    reset_seen = False
    operator_time = 0

    def stamp(value):
        nonlocal operator_time
        require(type(value) is int and value >= max(operator_time, latest["received_ns"]),
                "invalid operator clock")
        operator_time = value

    def exact_mask(actual, expected):
        return isinstance(actual, list) and all(type(x) is bool for x in actual) and actual == list(expected)

    def mask(o):
        model = SimpleNamespace(snapshot=SimpleNamespace(**o),
                                facts=[SimpleNamespace(**f) for f in o["model_facts"]])
        return list(mask_of(availability(registry, run["team"], o["model_facts"],
                                         ExecutionManager._valid_model_pose(model), o["phase"] == "RUNNING")))

    def encoded(o, count):
        return encoder.encode(o, o["model_facts"], o["raw_facts"], feedback[:count], mask(o))

    def same_boundary(a, b):
        if a["observation_id"] == b["observation_id"]:
            return True
        # Only the independent fixture may change while the native frame is frozen.
        return (external == SIMULATION_FIXTURE and a["tick"] == b["tick"]
                and a["acquired_ns"] == b["acquired_ns"] and a["received_ns"] == b["received_ns"]
                and all([f for f in a[k] if f["key"] != "data.is_firing"] ==
                        [f for f in b[k] if f["key"] != "data.is_firing"] for k in ("raw_facts","model_facts")))

    def check_external(o, f):
        if not external:
            require(f["status"] == Status.UNAVAILABLE and f["value"] is None, "unconfigured source")
            return
        now, age = o["fixture_evaluated_ns"], o["fixture_age_ns"]
        require(type(now) is int and now >= o["received_ns"] and f["source"] == external
                and f["origin"] == "independent_observer" and f["clock_domain"] == "host_monotonic"
                and f["ttl_s"] == .3 and f["sample_tick"] is None, "invalid fixture scope")
        if f["status"] in (Status.UNKNOWN, Status.INVALID):
            require(f["value"] is None and age is None, "invalid missing fact")
            return
        require(type(f["value"]) is bool and 0 < f["sampled_ns"] <= f["received_ns"] <= now
                and age == now-f["sampled_ns"] and type(age) is int
                and f["status"] == (Status.VALID if age <= 300_000_000 else Status.STALE), "fixture age mismatch")

    for event in report.rows:
        kind, d = event["kind"], event["payload"]
        require(not stop or kind == "decision_transition", "event after stop")
        if kind == "observation":
            require(latest is None or latest["phase"] != "ENDED", "observation after end")
            require(d["phase"] in ("READY", "RUNNING", "ENDED"), "invalid phase")
            if paused:
                require((d["phase"] == "ENDED" or same_boundary(latest,d)) and d["tick"] == paused["tick"], "simulation advanced while paused")
            latest = d
            require(d["team"] == run["team"] and d["slot"] == run["slot"] == 7 and
                    abs(d["sim_seconds"]-d["tick"]/20) < 1e-6, "snapshot scope or clock")
            raw = {f["key"]: f for f in d["raw_facts"]}
            require(list(raw) == [f.key for f in DEFINITIONS] and
                    all(f["key"] == "data.is_firing" or f["status"] != 1 or (raw[f["key"]]["status"] == 1 and
                         (f["sample_tick"] < raw[f["key"]]["sample_tick"] or
                          (f["sample_tick"] == raw[f["key"]]["sample_tick"] and f["value"] == raw[f["key"]]["value"])))
                        for f in d["model_facts"]), "invalid projection")
            for f in (*raw.values(), *d["model_facts"]):
                if f["key"] == "data.is_firing":
                    require(raw[f["key"]] == f, "inconsistent external observation")
                    check_external(d, f)
                elif f["status"] == 1:
                    require(f["source"] == "arena" and f["clock_domain"] == "simulation_tick"
                            and type(f["sample_tick"]) is int and 0 <= f["sample_tick"] <= d["tick"],
                            "unauthorized sample")
                    if f["ttl_s"] is not None:
                        require((d["tick"]-f["sample_tick"])/20 <= f["ttl_s"]+1e-9, "stale sample")
            snapshots[d["observation_id"]] = d
            for field in d["model_facts"]:
                if field["key"].startswith("data.robots["):
                    slot = int(field["key"].split("[")[1].split("]")[0])
                    require(field["entity_id"] == slot+(100 if run["team"] == "blue" else 0), "wrong identity")
                    if ".position." in field["key"]:
                        require(field["frame"] == FIELD_FRAME, "wrong frame")
        elif kind == "reset":
            require(not reset_seen and d["pre_advance_ticks"] == d["tick"] == latest["tick"] == 1
                    and latest["phase"] == "RUNNING", "invalid reset")
            reset_seen = True
        elif kind == "pause":
            require(reset_seen and paused is None and latest["phase"] == "RUNNING"
                    and latest["tick"] == d["tick"], "invalid pause")
            stamp(d["monotonic_ns"])
            paused = d
        elif kind == "resume":
            require(paused and paused["tick"] == d["tick"] == latest["tick"]
                    and latest["phase"] == "RUNNING", "invalid resume")
            stamp(d["monotonic_ns"])
            resumed, paused = d, None
        elif kind == "display":
            require(paused and latest["observation_id"] == d["observation_id"], "display outside pause")
            stamp(d["presented_at"])
            require(d["label_source"] == source and d["action_mask"] == mask(snapshots[d["observation_id"]]),
                    "stale display")
            displays[d["display_id"]] = d
        elif kind == "selection":
            require(paused and latest["observation_id"] == d["observation_id"], "selection outside pause")
            stamp(d["selected_at"])
            require(d["selected_at"] >= displays[d["display_id"]]["presented_at"], "selection clock")
            selections[d["selection_id"]] = d
        elif kind in ("selection_cancelled", "submission_rejected"):
            require(d["selection_id"] in selections and d["selection_id"] not in used | cancelled,
                    "invalid selection cancellation")
            stamp(d["monotonic_ns"])
            cancelled.add(d["selection_id"])
        elif kind == "intent":
            require(reset_seen and paused is None, "submission outside active play")
            i = d["intent"]
            oid = i["observation_id"]
            require(oid == latest["observation_id"] and latest["phase"] == "RUNNING", "stale intent")
            require(i["session_id"] == m["session_id"] and i["label_source"] == source and oid == d["observed"]
                    and i["decision_id"] not in intents and i["action_revision"] == registry.revision
                    and d["action_mask"] == mask(snapshots[oid]) and i["action_id"] in ORDER
                    and d["action_mask"][ORDER.index(i["action_id"])], "intent scope or mask")
            intents[i["decision_id"]] = i
        elif kind == "feedback":
            require(d["tick"] >= snapshots[d["observation_id"]]["tick"]
                    and (not feedback or feedback[-1]["tick"] <= d["tick"]), "feedback clock")
            states[d["command_id"]] = d
            feedback.append(d)
        elif kind == "stop":
            require(stop is None and latest["phase"] == "ENDED" and latest["tick"] == d["tick"]
                    and isinstance(d["reason"], str) and d["reason"], "stop without terminal observation")
            stop = d
        elif kind == "decision_transition":
            ref, action, cmd, meta = d["decision_id"], d["selected"], d["command_id"], d["meta"]
            first, after = snapshots[d["before"]], snapshots[d["after"]]
            require(ref and ref not in seen and d["number"] == len(rows)+1 and d["source"] == source,
                    "duplicate or foreign decision")
            seen.add(ref)
            require(first["phase"] == "RUNNING" and (first["tick"] == 1 if previous is None else
                    same_boundary(snapshots[previous["after"]],first) and not (previous["terminated"] or previous["truncated"])),
                    "decision gap")
            require(reset_seen and paused is None and after is latest, "missing reset, resume or current snapshot")
            ended = after["phase"] == "ENDED"
            require(d["terminated"] is (ended and stop is None) and d["truncated"] is (ended and stop is not None)
                    and d["takeover"] is (stop is not None and stop["reason"] == "takeover")
                    and d["start"] == first["tick"] and d["end"] == after["tick"]
                    and d["ticks"] == d["end"]-d["start"] and 0 < d["ticks"] <= PERIOD
                    and (ended or d["ticks"] == PERIOD), "invalid decision duration or end")
            require(d["feedback_range"] == [cursor, len(feedback)] and active == d["prior_command"] and
                    all(d["start"] <= f["tick"] <= d["end"] for f in feedback[cursor:]), "feedback gap")
            policy = encoded(first, cursor)
            require(exact_mask(d["action_mask"], policy.action_mask) and exact_mask(d["next_mask"], mask(after))
                    and policy.digest() == d["input_hash"] and encoded(after, len(feedback)).digest() == d["next_hash"],
                    "policy replay mismatch")
            require(action is None or action in ORDER and policy.action_mask[ORDER.index(action)], "illegal label")
            if meta:
                confidence = meta["confidence"]
                require(meta["quality"] == ("skip" if action is None else "unreviewed")
                        and (confidence is None or type(confidence) in (int, float) and 0 <= confidence <= 1)
                        and isinstance(meta["rationale"], str), "invalid metadata")
                sel = selections[meta["selection_id"]]
                require(resumed and resumed["tick"] == first["tick"] and
                        sel["selected_at"] <= resumed["monotonic_ns"] <= after["acquired_ns"],
                        "decision outside display interval")
                require(meta["expert_id"].strip() and sel["action_id"] == action and sel["observation_id"] == d["before"]
                        and sel["display_id"] == meta["display_id"] and sel["label_source"] == source
                        and sel["selection_id"] not in used | cancelled, "unlinked annotation")
                used.add(sel["selection_id"])
            require(source != "human_expert" or meta, "human label without display")
            intent = intents.pop(ref, None)
            if intent:
                submitted = snapshots[intent["observation_id"]]["tick"]
                require(intent["command_id"] == cmd and intent["action_id"] == action
                        and d["start"] <= submitted < d["end"] and (not active or
                        states[active]["state"] == "CANCELLED" and states[active]["tick"] <= submitted
                        and states[active]["action_id"] != action), "command switch mismatch")
            else:
                require(cmd == active or (cmd is None and active and states[active]["state"] in TERMINAL),
                        "orphan command")
            require(all(e["command_id"] in (active, cmd) for e in feedback[cursor:]), "foreign command")
            if action is not None and not intent:
                require(active is not None, "missing command request")
            if cmd:
                f = states[cmd]
                require(f["state"] == d["result"] and f["reason"] == d["reason"]
                        and action in (None, f["action_id"]), "command result mismatch")
            else:
                require(d["result"] == "NO_COMMAND", "missing command")
            active = cmd if cmd and states[cmd]["state"] not in TERMINAL else None
            frames = d["referee"]
            switch = reward_v1.switch_evidence(d, feedback, previous, first["model_facts"], ORDER, policy)
            require(len(frames) == d["ticks"]+1 and frames[0]["tick"] == d["start"]
                    and frames[0]["team"] == run["team"] and (not previous or previous["referee"][-1] == frames[0])
                    and d["reward"] == reward_v1.settle(frames, ref, switch), "reward replay mismatch")
            rows.append(dict(episode_id=episode, seed=run["seed"], team=run["team"], group=str(run["seed"]),
                             phase=policy.values[30], source=source, policy=policy, transition=d))
            cursor, previous = len(feedback), d
            resumed = None
        elif kind != "selection_rejected":
            raise ValueError("foreign event "+kind)
    outcome = report.summary["outcome"]
    require(rows and not intents and outcome["phase"] == "ENDED" and outcome["tick"] == previous["end"]
            and outcome["reaped"] and (previous["terminated"] or stop and stop["tick"] == previous["end"]
            and stop["reason"] == outcome["reason"]), "incomplete tail")
    require(all(stop and f["tick"] == stop["tick"] and f["command_id"] == active
                and f["state"] in TERMINAL for f in feedback[cursor:]), "unlinked tail feedback")
    # Between decisions the session can finish at the last boundary without an
    # extra physics tick. Keep the append-only record intact, but project the
    # real terminal observation, feedback and empty mask into the export.
    if stop and not previous["truncated"]:
        require(not previous["terminated"] and latest["observation_id"] != previous["after"],
                "ambiguous stop")
        terminal = encoded(latest, len(feedback))
        cmd = previous["command_id"]
        rows[-1]["boundary_after"] = previous["after"]
        rows[-1]["transition"] = dict(
            previous, after=latest["observation_id"], next_hash=terminal.digest(),
            next_mask=list(terminal.action_mask), truncated=True, takeover=stop["reason"] == "takeover",
            feedback_range=[previous["feedback_range"][0], len(feedback)],
            result=states[cmd]["state"] if cmd else previous["result"],
            reason=states[cmd]["reason"] if cmd else previous["reason"])
    for row in rows:
        cmd = row["transition"]["command_id"]
        row["final_execution"] = states[cmd]["state"] if cmd else "NO_COMMAND"
        row["tail_stop"] = bool(row is rows[-1] and stop)
        row["end_reason"] = outcome["reason"] if row is rows[-1] else None
        row["rules_hash"] = m["rules_hash"]
        row["binary_sha256"] = m["binary_sha256"]
        if row["transition"]["selected"] in ("R01", "R02"):
            # A measured difference is evidence only. Never attribute a gain to a zone.
            def hp_at(oid):
                return next(f for f in snapshots[oid]["model_facts"] if f["key"] == "data.self_hp")
            start, end = (hp_at(row["transition"][side]) for side in ("before", "after"))
            row["observed_hp_change"] = (end["value"]-start["value"]
                                         if start["status"] == end["status"] == 1 else None)
    return rows


def vote(votes, key, aid):
    """Record one adjudicator vote per snapshot. Return 1 for a duplicate."""
    require(key not in votes or votes[key] == aid, "contradictory duplicate review")
    repeated = int(key in votes)
    votes[key] = aid
    return repeated


def conflicts_for(annotations):
    return {ref for ref, votes in annotations.items() if len(set(votes.values())) > 1}


def summarize(rows, reviews=()):
    counts = {k: Counter() for k in ("actions", "teams", "phases", "sources", "execution", "quality")}
    counts["actions"].update(dict.fromkeys(ORDER, 0))
    counts["sources"].update(dict.fromkeys(SOURCES, 0))
    counts["teams"].update(red=0, blue=0)
    issues, support = Counter(), Counter(dict.fromkeys(ORDER, 0))
    labels, annotations = {}, defaultdict(dict)
    repeats = 0
    for r in rows:
        d = r["transition"]
        issues.update(d["reward"]["errors"])
        support.update(k for k, flag in zip(ORDER, d["action_mask"]) if flag)
        ref = (r["episode_id"], d["before"])
        require(ref not in labels, "duplicate observation")
        labels[ref] = r
        for k, value in zip(counts, (d["selected"] or "skip", r["team"], str(r["phase"]), r["source"],
                                     r["final_execution"], d["meta"].get("quality", "automated"))):
            counts[k][value] += 1
        if r["source"] == "human_expert" and d["selected"]:
            annotations[ref][d["meta"]["expert_id"]] = d["selected"]
    approved = set()
    for x in reviews:
        ref = (x["episode_id"], x["observation_id"])
        r = labels[ref]
        key, aid = x["expert_id"], x["action_id"]
        require(r["source"] == "human_expert" and key.strip() and aid in ORDER and
                r["policy"].action_mask[ORDER.index(aid)], "invalid review")
        repeats += vote(annotations[ref], key, aid)
        if x.get("approved") is True and aid == r["transition"]["selected"]:
            approved.add(ref)
    conflicts = conflicts_for(annotations)
    eligible = approved-conflicts
    return dict(distributions=counts, reward_errors=issues, legal_counts=support, decisions=len(rows), duplicate_reviews=repeats,
                disagreements=len(conflicts), human_labels=sum(r["source"] == "human_expert"
                and r["transition"]["selected"] is not None for r in rows)), eligible


def export(paths, output, *, reviews=(), groups=None, points=ACTIVE):
    registry = ActionRegistry.load(points)
    rows, rejected, ids = [], {}, set()
    for path in paths:
        try:
            report = EpisodeRecorder.validate(path)
            part = audit(report, registry)
            identity = report.manifest["episode_id"]
            require(identity not in ids, "duplicate episode")
            ids.add(identity)
            rows.extend(part)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            rejected[str(path)] = str(exc)
    stats, eligible = summarize(rows, reviews)
    groups = groups or {}
    require(isinstance(groups, dict) and all(isinstance(k, str) and v in SPLITS
                                            for k, v in groups.items()), "invalid split")
    stats["audit_groups"] = Counter(groups.get(r["group"], "unassigned") for r in rows)
    gates = []
    if not any(r["source"] == "human_expert" for r in rows):
        gates.append("no_expert_data")
    if rejected:
        gates.append("invalid_episodes")
    if len({(r["rules_hash"], r["binary_sha256"]) for r in rows}) > 1:
        gates.append("mixed_native_versions")
    if {groups.get(r["group"]) for r in rows if r["source"] == "human_expert"} != set(SPLITS):
        gates.append("incomplete_group_assignment")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    totals = Counter()
    with (output/"audit.jsonl").open("x") as audit_file:
        for r in rows:
            d, p = r["transition"], r["policy"]
            split = groups.get(r["group"])
            row = {k: v for k, v in r.items() if k not in ("policy", "transition")}
            row.update({k: v for k, v in d.items() if k != "referee"})
            row.update(contract(r["source"]), split=split, action_revision=registry.revision,
                       reviewed=(r["episode_id"], d["before"]) in eligible,
                       observation_schema=OBSERVATION_VERSION, schema_hash=SCHEMA_SHA256,
                       truncated=d["truncated"] or r["tail_stop"], label=ORDER.index(d["selected"]) if d["selected"] else None)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=audit_file)
            if (gates or (r["episode_id"], d["before"]) not in eligible or d["reward"]["errors"]
                    or row["truncated"] or r["final_execution"] in ("NO_COMMAND", "REJECTED") or d["takeover"]):
                continue
            sample = dict(episode_id=r["episode_id"], decision_id=d["decision_id"], label=row["label"],
                          policy_hash=po.HASH, tensors={k: v.tolist() for k, v in p.arrays().items()})
            with (output/(split+".jsonl")).open("a") as out:
                print(json.dumps(sample, allow_nan=False), file=out)
            totals[split] += 1
    stats.update(rejected=rejected, gates=gates, splits=groups, exported=dict(totals), episodes=len(ids),
                 usable=sum(totals.values()), action_order=ORDER, dataset_version=contract(SOURCES[0])["dataset_version"])
    (output/"quality.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2)+"\n")
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument("--points", type=Path, default=ACTIVE)
    parser.add_argument("--groups", type=Path)
    args = parser.parse_args()
    report = export(args.episodes, args.output, points=args.points,
                    reviews=list(map(json.loads, args.reviews.read_text().splitlines())) if args.reviews else [],
                    groups=json.loads(args.groups.read_text()) if args.groups else {})
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(int(bool(report["rejected"])))
