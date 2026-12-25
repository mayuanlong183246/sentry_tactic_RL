"""Append-only episode evidence and checked, versioned dataset inputs."""
from dataclasses import asdict, dataclass, field, is_dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4

from .observation import FIELD_ORDER, NORMALIZATION, OBSERVATION_VERSION, SCHEMA_SHA256, encode_slots
from .training_contract import POLICY_SOURCE, REWARD_SOURCE, PolicySample, RewardSignal, finite_scalar


RECORD_VERSION = "arena-episode-v1"
TERMINAL_STATES = frozenset({"SUCCEEDED", "REJECTED", "FAILED", "TIMED_OUT", "CANCELLED"})
FEEDBACK_STATES = TERMINAL_STATES | {"REQUESTED", "ACCEPTED", "SENT", "ACTIVE", "CANCEL_REQUESTED"}


def _json(value):
    def encode_dataclass(item):
        if is_dataclass(item):
            return asdict(item)
        raise TypeError(f"unsupported record value {type(item).__name__}")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, default=encode_dataclass)


def _write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(_json(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _read_json(payload: bytes) -> dict:
    value = json.loads(payload, parse_constant=_finite_float, parse_float=_finite_float,
                       object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _is_id(value: object) -> bool:
    return isinstance(value, str) and bool(value)


def _is_index(value: object, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


@dataclass(frozen=True)
class EpisodeReport:
    manifest: dict
    summary: dict
    rows: tuple[dict, ...]
    problems: tuple[str, ...]
    diagnostics: tuple[dict, ...] = ()

    @property
    def complete(self):
        return self.summary.get("complete") is True and not self.problems


class EpisodeRecorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.manifest = None
        self._events = self._diagnostic = None
        self._next = 1
        self._diagnostic_next = 1
        self._closed = False

    def begin(self, manifest):
        if self.manifest is not None:
            raise ValueError("episode recorder is already initialized")
        self.manifest = {**manifest, "record_version": RECORD_VERSION}
        _write_new(self.directory / "manifest.json", self.manifest)
        try:
            self._events = (self.directory / "events.jsonl").open("x", encoding="utf-8")
            self._diagnostic = (self.directory / "diagnostic.jsonl").open("x", encoding="utf-8")
        except BaseException:
            if self._events is not None:
                self._events.close()
            raise

    def _append(self, stream, index, kind, payload):
        if self._closed or stream is None:
            raise ValueError("episode recorder is closed")
        row = {
            "seq": index, "kind": kind, "episode_id": self.manifest["episode_id"],
            "session_id": self.manifest["session_id"], "payload": payload,
        }
        stream.write(_json(row) + "\n")
        stream.flush()
        return index

    def append(self, kind, payload):
        written = self._append(self._events, self._next, kind, payload)
        self._next += 1
        return written

    def append_diagnostic(self, kind, payload):
        written = self._append(self._diagnostic, self._diagnostic_next, kind, payload)
        self._diagnostic_next += 1
        return written

    def finish(self, outcome, *, complete):
        if self._closed:
            return
        self._closed = True
        flush_error = None
        for stream in (self._events, self._diagnostic):
            if stream is None or stream.closed:
                continue
            try:
                try:
                    stream.flush()
                    os.fsync(stream.fileno())
                finally:
                    stream.close()
            except OSError as error:
                flush_error = error
        if self.manifest is None or self._diagnostic is None:
            if flush_error is not None:
                raise flush_error
            return
        if flush_error is not None:
            outcome = {**outcome, "recording_failure": str(flush_error)}
        summary = {
            "complete": bool(complete and flush_error is None), "outcome": outcome, "events": self._next - 1,
            "diagnostics": self._diagnostic_next - 1,
            "sha256": {name: _sha(self.directory / name)
                       for name in ("manifest.json", "events.jsonl", "diagnostic.jsonl")},
        }
        temporary = self.directory / f".summary-{uuid4().hex}.tmp"
        _write_new(temporary, summary)
        os.replace(temporary, self.directory / "summary.json")
        if flush_error is not None:
            raise flush_error

    @staticmethod
    def validate(directory):
        directory = Path(directory)
        problems = []
        try:
            manifest = _read_json((directory / "manifest.json").read_bytes())
        except (OSError, ValueError, RecursionError):
            return EpisodeReport({}, {}, (), ("missing_or_invalid_manifest",))
        if not all(_is_id(manifest.get(key)) for key in ("episode_id", "session_id")):
            return EpisodeReport({}, {}, (), ("missing_or_invalid_manifest",))
        try:
            summary = _read_json((directory / "summary.json").read_bytes())
        except (OSError, ValueError, RecursionError):
            summary = {}
            problems.append("missing_or_invalid_summary")
        if manifest.get("record_version") != RECORD_VERSION:
            problems.append("record_version_mismatch")
        rows = _read_events(directory / "events.jsonl", manifest, problems)
        diagnostics = _read_events(directory / "diagnostic.jsonl", manifest, problems)
        if (
            type(summary.get("complete")) is not bool or not isinstance(summary.get("outcome"), dict)
            or not isinstance(summary.get("sha256"), dict)
            or not _is_index(summary.get("events")) or not _is_index(summary.get("diagnostics"))
        ):
            problems.append("invalid_summary_payload")
        else:
            if (summary["events"], summary["diagnostics"]) != (len(rows), len(diagnostics)):
                problems.append("event_count_mismatch")
            for name in ("manifest.json", "events.jsonl", "diagnostic.jsonl"):
                try:
                    actual = _sha(directory / name)
                except OSError:
                    actual = None
                if actual is None or summary["sha256"].get(name) != actual:
                    problems.append("digest_mismatch:" + name)
        _check_links(rows, manifest, problems, complete=summary.get("complete") is True)
        return EpisodeReport(manifest, summary, tuple(rows), tuple(problems), tuple(diagnostics))


def _read_events(path, manifest, problems):
    rows = []
    try:
        with path.open("rb") as stream:
            for index, line in enumerate(stream, 1):
                if not line.endswith(b"\n"):
                    problems.append(f"partial_tail:{path.name}")
                    break
                try:
                    row = _read_json(line)
                    if (
                        not _is_index(row["seq"], 1) or row["seq"] != index
                        or row["episode_id"] != manifest["episode_id"]
                        or row["session_id"] != manifest["session_id"]
                        or not _is_id(row["kind"]) or not isinstance(row["payload"], dict)
                    ):
                        raise ValueError("wrong identity, sequence or payload")
                except (ValueError, KeyError, TypeError, RecursionError):
                    problems.append(f"invalid_event:{path.name}:{index}")
                    break
                rows.append(row)
    except OSError:
        problems.append(f"unreadable:{path.name}")
    return rows


def _require(condition: object, problem: str) -> None:
    if not condition:
        raise ValueError(problem)


def _same(first: dict, second: dict, keys: tuple[str, ...]) -> bool:
    return all(first[key] == second[key] for key in keys)


def _valid_fact_value(value: object) -> bool:
    return type(value) in (bool, int) or (type(value) is float and math.isfinite(value))


@dataclass
class _EvidenceLinks:
    manifest: dict
    observations: dict[str, dict] = field(default_factory=dict)
    intents: dict[str, dict] = field(default_factory=dict)
    feedback: dict[str, dict] = field(default_factory=dict)
    policy_samples: set[str] = field(default_factory=set)
    displays: dict[str, dict] = field(default_factory=dict)
    selections: dict[str, dict] = field(default_factory=dict)
    submissions: dict[str, dict] = field(default_factory=dict)
    submission_results: set[str] = field(default_factory=set)
    transitions: dict[str, dict] = field(default_factory=dict)
    latest_tick: int = -1
    feedback_seq: int = 0
    transition_end: int | None = None
    ended: bool = False

    def _action_mask(self, data: dict) -> None:
        mask = data["action_mask"]
        _require(isinstance(mask, list) and len(mask) == len(self.manifest["action_order"])
                 and all(type(item) is bool for item in mask), "invalid_action_mask")

    def observation(self, data: dict) -> None:
        ref, tick = data["observation_id"], data["tick"]
        _require(_is_id(ref) and ref not in self.observations and _is_index(tick)
                 and tick >= self.latest_tick, "invalid_observation_order")
        _require(_same(data, self.manifest, ("episode_id", "session_id")), "observation_scope_mismatch")
        _require(_is_index(data["acquired_ns"], 1) and _is_index(data["received_ns"], data["acquired_ns"]),
                 "invalid_observation_clock")
        facts, raw, mask = data["model_facts"], data["raw_facts"], data["valid_mask"]
        keys = [fact["key"] for fact in facts]
        _require(keys == self.manifest["field_order"] and len(set(keys)) == len(keys),
                 "observation_field_order_mismatch")
        raw_keys = [fact["key"] for fact in raw]
        _require(len(set(raw_keys)) == len(raw_keys) and set(keys) <= set(raw_keys), "invalid_raw_fact_keys")
        for fact in (*raw, *facts):
            sample = fact.get("sample_tick")
            _require(sample is None or (_is_index(sample) and sample <= tick), "future_or_invalid_sample")
            if fact.get("clock_domain") == "simulation_tick" and sample is not None:
                _require(0 < fact["sampled_ns"] <= data["acquired_ns"]
                         and fact["sampled_ns"] <= fact["received_ns"] <= data["received_ns"],
                         "invalid_sample_clock")
            status = fact["status"]
            _require(_is_id(fact["key"]) and _is_index(status) and status <= 4, "invalid_fact_status")
            _require(status != 1 or _valid_fact_value(fact["value"]), "invalid_fact_value")
        expected_mask = [fact["status"] == 1 for fact in facts]
        _require(isinstance(mask, list) and all(type(item) is bool for item in mask)
                 and mask == expected_mask, "observation_valid_mask_mismatch")
        projection = [(fact["key"], fact["entity_id"], fact["status"],
                       fact["value"] if fact["status"] == 1 else None) for fact in facts]
        digest = hashlib.sha256(json.dumps(projection, allow_nan=False, separators=(",", ":")).encode()).hexdigest()
        _require(data["projection_hash"] == digest, "observation_projection_mismatch")
        self.observations[ref] = data
        self.latest_tick = tick

    def intent(self, data: dict) -> None:
        intent = data["intent"]
        ref = intent["decision_id"]
        _require(_is_id(ref) and _is_id(intent["command_id"]), "invalid_intent_id")
        _require(data["observed"] in self.observations, "unlinked_intent_observation")
        self._action_mask(data)
        existing = self.intents.get(ref)
        _require(existing is None or existing["intent"] == intent, "duplicate_decision_id")
        # A rejected request can contain a stale observation ID or old session.
        self.intents[ref] = data

    def policy_decision(self, data: dict) -> None:
        ref = data["decision_id"]
        pending = self.intents.get(ref)
        _require(pending is not None and ref not in self.policy_samples, "unlinked_policy_sample")
        intent = pending["intent"]
        first = self.observations[pending["observed"]]
        _require(intent["label_source"] == POLICY_SOURCE and intent["observation_id"] == first["observation_id"]
                 and data["projection_hash"] == first["projection_hash"]
                 and _same(data, intent, ("observation_id", "command_id", "action_id", "action_revision"))
                 and data["action_revision"] == self.manifest["action_revision"]
                 and data["command_id"] not in self.feedback
                 and _mask_allows(intent["action_id"], pending["action_mask"], self.manifest["action_order"]),
                 "unlinked_policy_sample")
        PolicySample(data["policy_version"], data["log_prob"], data.get("value_estimate"))
        self.policy_samples.add(ref)

    def command_feedback(self, data: dict) -> None:
        prior = self.feedback.get(data["command_id"])
        original = self.intents.get(data["decision_id"])
        _require(original is not None and _same(data, self.manifest, ("episode_id", "session_id", "backend"))
                 and _same(data, original["intent"], ("session_id", "observation_id", "action_id", "command_id")),
                 "unlinked_feedback")
        state, tick, event_seq = data["state"], data["tick"], data["event_seq"]
        _require(state in FEEDBACK_STATES and _is_index(tick) and _is_index(event_seq, 1)
                 and event_seq == self.feedback_seq + 1, "invalid_feedback_order")
        _require((prior is None) == (state == "REQUESTED"), "missing_or_duplicate_feedback_request")
        if prior is not None:
            _require(prior["state"] not in TERMINAL_STATES and prior["decision_id"] == data["decision_id"]
                     and tick >= prior["tick"], "invalid_feedback_progression")
        received, measured = data["received_at"], data["measured_at"]
        _require(_is_index(received, 1) and (measured is None or _is_index(measured, 1) and measured <= received),
                 "invalid_feedback_clock")
        if state in ("SUCCEEDED", "CANCELLED"):
            source = self.observations.get(data["observation_id"])
            _require(source is not None and measured is not None and measured > source["acquired_ns"]
                     and tick > source["tick"] and data["ack_source"] == "scoped_measurement",
                     "feedback_missing_fresh_measurement")
        self.feedback[data["command_id"]] = data
        self.feedback_seq = event_seq

    def display(self, data: dict) -> None:
        ref = data["display_id"]
        snapshot = self.observations.get(data["observation_id"])
        _require(_is_id(ref) and ref not in self.displays and snapshot is not None
                 and data["projection_hash"] == snapshot["projection_hash"]
                 and data["action_revision"] == self.manifest["action_revision"], "unlinked_display")
        self._action_mask(data)
        self.displays[ref] = data

    def selection(self, data: dict) -> None:
        ref = data["selection_id"]
        display = self.displays.get(data["display_id"])
        _require(_is_id(ref) and ref not in self.selections and display is not None
                 and data["session_id"] == self.manifest["session_id"]
                 and _same(data, display, ("observation_id", "projection_hash", "action_revision",
                                           "action_mask", "label_source")), "unlinked_selection")
        self._action_mask(data)
        self.selections[ref] = data

    def submission(self, data: dict) -> None:
        ref = data["selection_id"]
        selection = self.selections.get(ref)
        _require(selection is not None and ref not in self.submissions and _is_id(data["command_id"])
                 and _same(data, selection, ("display_id", "observation_id", "selected_at"))
                 and data["start_tick"] == self.observations[data["observation_id"]]["tick"],
                 "unlinked_submission")
        self.submissions[ref] = data

    def submission_result(self, data: dict) -> None:
        ref = data["selection_id"]
        submission = self.submissions.get(ref)
        intent = self.intents.get(ref)
        _require(submission is not None and intent is not None and ref not in self.submission_results
                 and _same(submission, intent["intent"], ("command_id", "observation_id"))
                 and _same(intent["intent"], self.selections[ref], ("action_id", "label_source"))
                 and type(data["accepted"]) is bool, "unlinked_submission_result")
        transition = self.transitions.get(ref)
        if data["accepted"]:
            _require(transition is not None and data["command_id"] == transition["command_id"]
                     and data["actual_end_tick"] == self.observations[transition["after"]]["tick"],
                     "unlinked_submission_transition")
        else:
            _require(transition is None, "rejected_submission_has_transition")
        self.submission_results.add(ref)

    def transition(self, data: dict) -> None:
        first, after = self.observations.get(data["before"]), self.observations.get(data["after"])
        ticks = data["ticks"]
        _require(first is not None and after is not None and _is_index(ticks, 1)
                 and after["tick"] - first["tick"] == ticks, "unlinked_transition")
        _require(type(data["terminated"]) is bool and type(data["truncated"]) is bool
                 and not (data["terminated"] and data["truncated"]), "invalid_transition_end_flags")
        _require(not self.ended and (self.transition_end is None or first["tick"] == self.transition_end)
                 and after["tick"] == self.latest_tick, "duplicate_or_discontinuous_transition")
        _require(data["decision_id"] is None or data["decision_id"] not in self.transitions,
                 "duplicate_transition_decision")
        self.transition_end = after["tick"]
        self.ended = data["terminated"] or data["truncated"]
        if data.get("reward_source") == REWARD_SOURCE:
            RewardSignal(data["reward"], data["reward_version"], tuple(map(tuple, data["reward_components"])))
        self._action_mask(data)
        ref, command = data["decision_id"], data["command_id"]
        if ref is not None:
            intent = self.intents.get(ref)
            _require(intent is not None and intent["observed"] == data["before"]
                     and intent["intent"]["session_id"] == self.manifest["session_id"]
                     and intent["intent"]["action_id"] == data["selected_action"]
                     and intent["action_mask"] == data["action_mask"], "unlinked_transition_intent")
            self.transitions[ref] = data
        if command is None:
            _require(data["applied_action"] is None and ref is None, "unlinked_transition_command")
        else:
            feedback = self.feedback.get(command)
            # A continue decision refers to the command it actually advanced.
            _require(feedback is not None and feedback["action_id"] == data["applied_action"]
                     and feedback["state"] != "REJECTED" and feedback["tick"] <= after["tick"],
                     "unlinked_transition_command")


def _check_links(rows: list[dict], manifest: dict, problems: list[str], *, complete: bool) -> None:
    links = _EvidenceLinks(manifest)
    handlers = {
        "observation": links.observation, "intent": links.intent, "feedback": links.command_feedback,
        "display": links.display, "selection": links.selection, "submission": links.submission,
        "submission_result": links.submission_result, "transition": links.transition,
        "policy_decision": links.policy_decision,
    }
    for row in rows:
        if row["kind"] == "arena_ground_truth":
            problems.append(f"diagnostic_in_authorized_stream:{row['seq']}")
            continue
        handler = handlers.get(row["kind"])
        if handler is None:
            continue
        try:
            handler(row["payload"])
        except ValueError as error:
            problems.append(f"{error}:{row['seq']}")
        except (KeyError, TypeError, AttributeError):
            problems.append(f"malformed_reference_payload:{row['seq']}")
    if complete:
        if any(item["state"] not in TERMINAL_STATES for item in links.feedback.values()):
            problems.append("unclosed_command")
        if links.submissions.keys() - links.submission_results:
            problems.append("unclosed_submission")


@dataclass(frozen=True)
class DataViews:
    episode_id: str
    bc: tuple[dict, ...]
    dagger: tuple[dict, ...]
    ppo: tuple[dict, ...]
    missing: dict[str, int]
    provenance: str


def _mask_allows(action_id, mask, action_order):
    return action_id in action_order and mask[action_order.index(action_id)] is True


def data_views(report: EpisodeReport, *, allow_fixture: bool = False) -> DataViews:
    """Read authorized observations and decision records without running a trainer.

    Non-native fixture reports require explicit opt-in for contract tests.
    """
    if not report.complete:
        raise ValueError("incomplete episodes are diagnostic only")
    backend = report.manifest.get("backend")
    synthetic = backend == "synthetic_contract_test" and allow_fixture
    if (backend != "native_match" and not synthetic) or (
        report.manifest.get("action_scope") == "isolated_battle_observation_validation"
    ):
        raise ValueError("a native_match training-compatible episode is required")
    if (report.manifest.get("schema") != OBSERVATION_VERSION or report.manifest.get("schema_hash") != SCHEMA_SHA256
            or tuple(report.manifest.get("field_order", ())) != FIELD_ORDER
            or report.manifest.get("normalization") != NORMALIZATION):
        raise ValueError("episode has an unsupported model input contract")
    action_order = report.manifest["action_order"]
    index = {}
    policy_at_boundary, feedback_at_boundary, transitions = {}, {}, []
    for row in report.rows:
        kind, payload = row["kind"], row["payload"]
        index.setdefault(kind, []).append(payload)
        if kind == "policy_decision" and _is_id(payload.get("decision_id")):
            policy_at_boundary[payload["decision_id"]] = payload
        elif kind == "feedback":
            feedback_at_boundary[payload["command_id"]] = payload
        elif kind == "transition":
            transitions.append((payload, policy_at_boundary.get(payload["decision_id"], {}),
                                feedback_at_boundary.get(payload["command_id"])))
    observations = {row["observation_id"]: row for row in index.get("observation", [])}
    displays = {row["display_id"]: row for row in index.get("display", [])}
    selections = {row["selection_id"]: row for row in index.get("selection", [])}
    result_by_selection = {row["selection_id"]: row for row in index.get("submission_result", [])}
    by_decision = {row["intent"]["decision_id"]: row["intent"] for row in index.get("intent", [])}
    feedback = {row["command_id"]: row for row in index.get("feedback", [])}
    accepted_labels = {}
    bc, corrections, ppo = [], [], []
    missing = {"human_labels": 0, "dagger_corrections": 0, "ppo_rewards": 0, "ppo_policy_metadata": 0}

    for selection in selections.values():
        submitted = result_by_selection.get(selection["selection_id"], {})
        display = displays.get(selection["display_id"])
        intent = by_decision.get(selection["selection_id"], {})
        execution = feedback.get(submitted.get("command_id"))
        if not (
            selection.get("label_source") == "human" and submitted.get("accepted") is True
            and display and display.get("label_source") == "human"
            and display["observation_id"] == selection["observation_id"]
            and selection["action_mask"] == display["action_mask"]
            and selection["projection_hash"] == display["projection_hash"]
            and intent.get("label_source") == "human"
            and intent.get("action_id") == selection["action_id"]
            and _mask_allows(selection["action_id"], display["action_mask"], action_order)
            and execution is not None
        ):
            missing["human_labels"] += 1
            continue
        row = {
            "episode_id": report.manifest["episode_id"],
            "observation": _training_view(observations[selection["observation_id"]]),
            "action_mask": display["action_mask"], "label": selection["action_id"],
            "decision_id": selection["selection_id"],
            "feedback": _public_feedback(execution),
        }
        accepted_labels[selection["selection_id"]] = row, execution["action_id"]
        bc.append(row)

    for correction in index.get("correction", []):
        ref = correction.get("selection_id")
        label, applied = accepted_labels.get(ref, (None, None)) if _is_id(ref) else (None, None)
        if not (
            label and _is_id(correction.get("policy_version"))
            and correction.get("owner_after") == "human"
            and _is_index(correction.get("intervention_ns"), 1)
            and correction.get("proposal_action") in action_order
            and correction.get("executed_action") == applied
        ):
            missing["dagger_corrections"] += 1
            continue
        corrections.append({**label, "policy_version": correction["policy_version"],
                            "proposal_action": correction["proposal_action"],
                            "executed_action": correction["executed_action"],
                            "intervention_ns": correction["intervention_ns"]})
    if not index.get("correction"):
        missing["dagger_corrections"] = 1

    sampled_decisions = set()
    for transition, metadata, execution in transitions:
        reward, version = transition.get("reward"), transition.get("reward_version")
        has_reward = (
            finite_scalar(reward) and _is_id(version)
            and (synthetic and transition.get("reward_source") == "synthetic"
                 or transition.get("reward_source") == REWARD_SOURCE)
            and not version.startswith("smoke_")
        )
        decision_id = transition["decision_id"]
        if synthetic:
            metadata = policy_at_boundary.get(decision_id, {})
        probability = metadata.get("log_prob")
        intent = by_decision.get(decision_id, {})
        first, after = observations[transition["before"]], observations[transition["after"]]
        bound = (synthetic or (
            intent.get("label_source") == POLICY_SOURCE
            and metadata.get("observation_id") == first["observation_id"]
            and metadata.get("projection_hash") == first["projection_hash"]
            and metadata.get("command_id") == intent.get("command_id")
            and metadata.get("action_id") == transition["selected_action"]
            and metadata.get("action_revision") == report.manifest["action_revision"]
        ))
        has_policy = (
            bound and _is_id(decision_id) and decision_id not in sampled_decisions
            and _is_id(metadata.get("policy_version")) and finite_scalar(probability) and probability <= 0
            and transition["applied_action"] and execution is not None and execution["tick"] <= after["tick"]
            and _mask_allows(transition["selected_action"], transition["action_mask"], action_order)
        )
        if not has_reward:
            missing["ppo_rewards"] += 1
        if not has_policy and (decision_id is not None or has_reward):
            missing["ppo_policy_metadata"] += 1
        if not (has_reward and has_policy):
            continue
        sampled_decisions.add(decision_id)
        ppo.append({
            **{key: transition[key] for key in (
                "before", "after", "decision_id", "selected_action", "command_id", "applied_action",
                "ticks", "terminated", "truncated", "reason", "action_mask", "reward", "reward_source", "reward_version",
            )},
            "episode_id": report.manifest["episode_id"], "tick": first["tick"], "next_tick": after["tick"],
            "observation": _training_view(first), "next_observation": _training_view(after),
            "execution_feedback": _public_feedback(execution),
            "reward_components": transition.get("reward_components", ()),
            "policy_version": metadata["policy_version"], "log_prob": probability,
            "value_estimate": metadata.get("value_estimate"),
        })
    if not selections:
        missing["human_labels"] = 1
    return DataViews(report.manifest["episode_id"], tuple(bc), tuple(corrections), tuple(ppo),
                     missing, backend)


def _training_view(observation):
    encoded = encode_slots((fact["value"], fact["status"]) for fact in observation["model_facts"])
    return {
        "observation_id": observation["observation_id"], "projection_hash": observation["projection_hash"],
        "values": encoded.values, "status": encoded.status, "valid_mask": encoded.valid_mask,
    }


def _public_feedback(feedback):
    if feedback is None:
        return None
    return {key: feedback[key] for key in ("command_id", "state", "reason", "tick", "ack_source")}


def split_episodes(reports, *, validation_fraction=.2, seed=0):
    if not 0 <= validation_fraction <= 1:
        raise ValueError("validation_fraction must be in [0, 1]")
    seen = set()
    train, validation = [], []
    for report in reports:
        if not report.complete:
            raise ValueError("episode is incomplete")
        ident = report.manifest["episode_id"]
        if ident in seen:
            raise ValueError("duplicate episode identity")
        seen.add(ident)
        run = report.manifest.get("run", {})
        group = (run.get("map_name"), report.manifest.get("rules_hash"), run.get("seed"))
        # Reruns and opposing viewpoints of the same native starting scenario
        # belong to one split even when they were recorded with different IDs.
        key = _json((seed, group if all(item is not None for item in group) else ident))
        bucket = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") / 2**64
        (validation if bucket < validation_fraction else train).append(report)
    return tuple(train), tuple(validation)


def model_contract(manifest):
    names = (
        "schema", "schema_hash", "field_order", "normalization", "action_revision",
        "action_order", "mask_version",
    )
    contract = {name: manifest[name] for name in names}
    contract["dtype"] = {"values": "float32", "status": "uint8", "valid_mask": "int8"}
    return contract


def check_model_contract(candidate, manifest):
    """Check compatibility metadata without importing any model runtime."""
    expected = model_contract(manifest)
    for name, value in expected.items():
        actual = candidate.get(name)
        if name in ("action_order", "field_order"):
            if not isinstance(actual, (tuple, list)) or tuple(actual) != tuple(value):
                raise ValueError(f"incompatible model contract: {name}")
        elif actual != value:
            raise ValueError(f"incompatible model contract: {name}")
    return expected
