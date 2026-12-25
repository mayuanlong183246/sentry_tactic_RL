"""Decision-level Arena v1 session. Previous fixture sessions remain isolated."""
from pathlib import Path
import time
from uuid import uuid4

from . import policy_observation as po, reward_v1
from .action_points import CONTRACT, public_geometry
from .battle_backend import BattleEngineAdapter
from .execution import ActionRegistry, ExecutionManager, Intent
from .observation import Status, present, ExternalBool, SIMULATION_FIXTURE
from .session import DemonstrationAPI, EpisodeSession, Phase, SessionError, Submission

ACTIVE = Path(__file__).resolve().parents[3] / "config/rl_action_points/active.json"
ORDER = tuple(CONTRACT["actions"])
SOURCES = ("human_expert", "rule_policy", "validation_policy", "synthetic_fixture")
PERIOD = 100


def contract(source):
    return dict(dataset_version="arena-bc-v1.0-approved", policy_version=po.VERSION, policy_hash=po.HASH,
                mask_version="arena-recovery-mask-v3", reward_version=reward_v1.VERSION, q_hash=reward_v1.RULE_HASH,
                source=source, period_ticks=PERIOD, registry_version=CONTRACT["registry_version"])


def availability(registry, team, facts, pose_ok, running):
    """Mask uses only projected fields and public static geometry."""
    if tuple(a.action_id for a in registry.actions) != ORDER:
        raise ValueError("wrong action order")
    geometry = public_geometry()
    fields = {f["key"]: f for f in facts}

    def value(k):
        f = fields["data."+k]
        return f["value"] if f["status"] == Status.VALID else None

    area = value(f"areas[{3 if team == 'red' else 4}].control")
    hp = value("self_hp")
    rows = {}
    for a in registry.actions:
        key = a.action_id
        reasons, notes = [], []
        if not a.enabled:
            reasons.append("dynamic_target_deferred")
        else:
            p = registry.resolve_target(key, team, registry.config_version)
            errors, warnings = geometry.inspect(team, p.x, p.y, CONTRACT["actions"][key]["zone"])
            reasons.extend(errors)
            reasons.extend(w for w in warnings if w.startswith(("现有导航后端", "从出生点")))
            notes.extend(w for w in warnings if w.startswith("位于对应控制区外"))
            if key == "R02":
                _, zone_warnings = geometry.inspect(team, p.x, p.y, "own:outpost")
                reasons.extend(w for w in zone_warnings if w.startswith("位于对应控制区外"))
        supported = not reasons
        if key == "D04" and area != 2:
            reasons.append("fortress_inactive_or_unknown")
        if key == "R02":
            if area != 0:
                reasons.append("full_control_unconfirmed")
            if hp is None or value("self_max_hp") is None or hp >= value("self_max_hp"):
                reasons.append("missing_hp_unconfirmed")
        if not running:
            reasons.append("ended")
        if not pose_ok:
            reasons.append("pose_unavailable")
        if hp is None or hp <= 0:
            reasons.append("hp_unavailable_or_zero")
        rows[key] = dict(registered=True, configured=a.enabled, supported=supported,
                         available=not reasons, reasons=reasons, notes=notes)
    return rows


def mask_of(rows):
    return tuple(rows[k]["available"] for k in ORDER)


class DecisionSession(EpisodeSession):
    arena_points = True

    def __init__(self, config, output_dir, *, source="validation_policy", points=ACTIVE,
                 engine_factory=BattleEngineAdapter, fixture_schedule=None):
        if source not in SOURCES:
            raise ValueError("unrecognized source")
        if source == "human_expert" and (engine_factory is not BattleEngineAdapter or config.duration != 420):
            raise ValueError("human collection requires a full native Battle")
        if fixture_schedule is not None and (source not in ("validation_policy", "synthetic_fixture")
                or any(type(k) is not int or k < 0 or type(v) is not bool for k,v in fixture_schedule.items())):
            raise ValueError("test schedule is restricted to explicit validation sessions")
        self.fixture_schedule = dict(fixture_schedule) if fixture_schedule is not None else None
        self.source = source
        self.points = Path(points)
        super().__init__(config, output_dir, engine_factory=engine_factory, action_registry=ActionRegistry.load(points),
                         external_source=SIMULATION_FIXTURE if fixture_schedule is not None else None)

    def _refresh(self):
        model = super()._refresh()
        tick = model.snapshot.tick
        if self.fixture_schedule is not None and tick in self.fixture_schedule and tick not in self._injected:
            sample = ExternalBool(self.session_id, SIMULATION_FIXTURE, self.fixture_schedule[tick], time.monotonic_ns())
            self._observations.ingest_is_firing(sample)
            self._injected.add(tick)
            self._project()
        return self._model

    def _contract(self):
        return contract(self.source)

    def reset(self, seed=None):
        self._injected = set()
        self.encoder = po.FeatureAdapter()
        self.count = 0
        self.busy = False
        self.last = None
        super().reset(seed)
        return self.policy()

    def step(self, *args, **kwargs):
        raise SessionError("use decide at an Arena decision boundary")

    def in_flight(self):
        command = self._execution.active_id
        return self._execution.feedback(command).action_id if command else None

    def eligibility(self, model=None):
        m = model or self.observe()
        return availability(self.registry, m.snapshot.team, [vars(f) for f in m.facts],
                            ExecutionManager._valid_model_pose(m), self.phase in (Phase.RUNNING, Phase.PAUSED))

    def action_masks(self):
        return mask_of(self.eligibility())

    def present(self):
        model = self.observe()
        self._record_snapshot(model)
        return present(model, mask_of(self.eligibility(model)), self.registry.revision)

    def policy(self, display=None):
        m = display.model if display else self.observe()
        return self.encoder.encode(vars(m.snapshot), [vars(f) for f in m.facts],
                                   [vars(f) for f in self._raw.facts],
                                   [vars(e) for e in self._execution.events],
                                   display.action_mask if display else mask_of(self.eligibility(m)))

    def decide(self, action, *, pump=None):
        if self.source == "human_expert":
            raise SessionError("human labels require a displayed selection")
        return self._run(action, {}, pump)

    def _run(self, action, meta, pump):
        self._check_owner()
        if self.busy or self.phase != Phase.RUNNING:
            raise SessionError("not a running decision boundary")
        if self.registry != ActionRegistry.load(self.points):
            raise SessionError("point file changed, reset with a new session")
        if action is not None and (action not in ORDER or not self.action_masks()[ORDER.index(action)]):
            raise SessionError("illegal selection")
        self.busy = True
        try:
            return self._cycle(action, meta, pump)
        except BaseException as error:
            if self.phase != Phase.BROKEN:
                self._mark_broken(error)
            raise
        finally:
            self.busy = False

    def _decision_id(self):
        return uuid4().hex

    def _cycle(self, action, meta, pump):
        decision = self._decision_id()
        before = self.present()
        policy = self.policy(before)
        start_facts = [vars(f) for f in before.model.facts]
        start = before.model.snapshot
        manager = self._execution
        previous = manager.active_id
        switching = previous and action and manager.feedback(previous).action_id != action
        cursor = len(manager.events)
        command = previous
        frames = [reward_v1.capture(self._view)]
        pending = action is not None and (not previous or switching)
        if switching:
            self.cancel(previous)
            command = None
        takeover = False
        reason = None
        for _ in range(PERIOD):
            if self.phase == Phase.ENDED:
                break
            if pending and not manager.active_id:
                pending = False
                current = self.present()
                if previous and manager.feedback(previous).state != "CANCELLED":
                    reason = "cancellation_unconfirmed"
                elif not current.action_mask[ORDER.index(action)]:
                    reason = "mask_changed"
                else:
                    command = uuid4().hex
                    oid = current.model.snapshot.observation_id
                    request = Intent(self.session_id, oid, decision, action, command, self.registry.revision, self.source)
                    self._record("intent", dict(intent=request, observed=oid, action_mask=current.action_mask))
                    manager.submit(request, current.model, self._view)
                    self._flush_feedback()
            self._advance(manager.control_for(self._view))
            frames.append(reward_v1.capture(self._view))
            if self.phase == Phase.RUNNING and pump:
                instruction = pump(self._snapshot.tick)
                if instruction in ("takeover", "stop"):
                    takeover = instruction == "takeover"
                    self.stop(reason=instruction)
                    break
        after = self.present()
        end = after.model.snapshot
        ended = self.phase == Phase.ENDED
        feedback = manager.feedback(command) if command else None
        self.count += 1
        row = dict(decision_id=decision, number=self.count, before=start.observation_id, after=end.observation_id,
                   ticks=end.tick-start.tick, start=start.tick, end=end.tick, source=self.source, meta=meta,
                   action_mask=before.action_mask, next_mask=after.action_mask, selected=action,
                   command_id=command, prior_command=previous, feedback_range=[cursor, len(manager.events)],
                   result=feedback.state if feedback else "NO_COMMAND",
                   reason=feedback.reason if feedback else reason or ("switch_incomplete" if pending else "idle"),
                   input_hash=policy.digest(), next_hash=self.policy(after).digest(),
                   terminated=ended and self._stop_reason is None, truncated=ended and self._stop_reason is not None,
                   takeover=takeover, referee=frames)
        evidence = reward_v1.switch_evidence(row, [vars(e) for e in manager.events], self.last, start_facts, ORDER, policy)
        row["reward"] = reward_v1.settle(frames, decision, evidence)
        self._record("decision_transition", row)
        self.last = row
        return row


class ExpertAPI(DemonstrationAPI):
    def __init__(self, session, expert_id):
        if not isinstance(expert_id, str) or not expert_id.strip():
            raise ValueError("expert identity required")
        super().__init__(session)
        self.expert_id = expert_id.strip()
        self.label_source = session.source

    def submit(self, selection, *, confidence=None, rationale="", pump=None):
        self._sync()
        if self._selections.get(selection.selection_id) != selection:
            raise SessionError("unknown or altered selection")
        if selection.selection_id in self._receipts:
            return self._receipts[selection.selection_id]
        s = self.session
        if not isinstance(rationale, str):
            raise ValueError("rationale must be text")
        if confidence is not None and (type(confidence) not in (float, int) or not 0 <= confidence <= 1):
            raise ValueError("confidence must be in [0,1]")
        action = selection.action_id
        current = self._displays[selection.display_id].display
        if (s.phase != Phase.PAUSED or s.present() != current or s.registry != ActionRegistry.load(s.points)
                or (action is not None and (action not in ORDER or not current.action_mask[ORDER.index(action)]))):
            receipt = self._reject(selection, "stale_or_masked")
        else:
            meta = dict(expert_id=self.expert_id, confidence=confidence, rationale=rationale,
                        selection_id=selection.selection_id, display_id=selection.display_id,
                        quality="skip" if action is None else "unreviewed")
            s.resume()
            row = s._run(action, meta, pump)
            ok = row["result"] not in ("REJECTED", "NO_COMMAND") or action is None
            receipt = Submission(ok, row["reason"], row)
        self._receipts[selection.selection_id] = receipt
        return receipt
