"""Optional Gymnasium adapter for the isolated fixture. No training dependencies."""
import gymnasium as gym
import numpy as np

from .engine import DT
from .observation import FIELD_ORDER, encode
from .session import Phase


class ArenaGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, session, *, ticks_per_step=2, max_steps=None, include_ids=True):
        super().__init__()
        if not session.registry.actions:
            raise ValueError("Gym requires an explicit fixture action registry")
        if not any(entry.enabled and entry.verb == "continue" for entry in session.registry.actions):
            raise ValueError("Gym requires an enabled continuation action for persistent commands")
        if type(ticks_per_step) is not int or not 1 <= ticks_per_step <= 20:
            raise ValueError("invalid tick count")
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError("max_steps must be a positive integer")
        self.session = session
        self.include_ids = include_ids
        self.ticks_per_step = ticks_per_step
        self.max_steps = max_steps
        self.steps = 0
        self.action_space = gym.spaces.Discrete(len(session.registry.actions))
        shape = (len(FIELD_ORDER),)
        limit = np.finfo(np.float32).max
        self.observation_space = gym.spaces.Dict({
            "values": gym.spaces.Box(-limit, limit, shape=shape, dtype=np.float32),
            "status": gym.spaces.Box(0, 4, shape=shape, dtype=np.uint8),
            "valid_mask": gym.spaces.MultiBinary(len(FIELD_ORDER)),
        })

    @staticmethod
    def _observation(model):
        data = encode(model)
        return {
            "values": np.asarray(data.values, dtype=np.float32),
            "status": np.asarray(data.status, dtype=np.uint8),
            "valid_mask": np.asarray(data.valid_mask, dtype=np.int8),
        }

    def action_masks(self):
        return np.asarray(self.session.action_masks(), dtype=bool)

    def _info(self, model, *, ticks, reason, feedback=(), command_id=None, result=None):
        info = {
            "tick": model.snapshot.tick, "ticks": ticks, "duration_s": ticks * DT, "reason": reason,
            "schema_hash": model.schema_hash, "projection_hash": model.projection_hash,
            "action_masks": self.action_masks(),
            "feedback": tuple((event.state, event.reason, event.ack_source, event.tick) for event in feedback),
            "reward_version": result.reward_version if result is not None else None,
            "reward_source": result.reward_source if result is not None else None,
            "reward_components": result.reward_components if result is not None else (),
        }
        # Recording identities are unique even for identical seeded trajectories.
        if self.include_ids:
            info.update(episode_id=model.snapshot.episode_id, session_id=model.snapshot.session_id,
                        observation_id=model.snapshot.observation_id, command_id=command_id)
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("this fixture has no reset options")
        model = self.session.reset(seed=seed)
        self.steps = 0
        return self._observation(model), self._info(model, ticks=self.session.reset_advance_ticks, reason=None)

    def step(self, action):
        if self.session.phase != Phase.RUNNING:
            raise RuntimeError("reset before stepping this environment")
        if not self.action_space.contains(action):
            raise ValueError("action is not an index in the fixture registry")
        entry = self.session.registry.actions[int(action)]
        intent = self.session.make_intent(entry.action_id, label_source="gym_fixture")
        result = self.session.step(
            intent, ticks=self.ticks_per_step, smoke_reward=True,
            truncate_after=self.max_steps is not None and self.steps + 1 >= self.max_steps,
        )
        if result.ticks:
            self.steps += 1
        return (
            self._observation(result.observation), result.reward if result.reward is not None else 0.0,
            result.terminated, result.truncated,
            self._info(result.observation, ticks=result.ticks, reason=result.reason,
                       feedback=result.feedback, command_id=result.command_id, result=result),
        )

    def close(self):
        self.session.close()


class DecisionGymEnv(gym.Env):
    """Strict adapter. Unknown reward is an error, never an invented zero."""
    metadata = {"render_modes": []}

    def __init__(self, session, *, include_ids=True):
        from .decision import DecisionSession
        super().__init__()
        if not isinstance(session, DecisionSession) or session.source == "human_expert":
            raise ValueError("a non-human DecisionSession is required")
        self.session = session
        self.include_ids = include_ids
        self.action_space = gym.spaces.Discrete(12)
        self.observation_space = gym.spaces.Dict({
            "continuous": gym.spaces.Box(-np.inf, np.inf, (61,), np.float32),
            "discrete": gym.spaces.Box(0, 1, (24,), np.float32),
            "status": gym.spaces.Box(0, 4, (69,), np.uint8),
            "valid": gym.spaces.MultiBinary(69),
            "status_onehot": gym.spaces.Box(0, 1, (69, 5), np.float32),
            "action_mask": gym.spaces.MultiBinary(12),
        })

    @staticmethod
    def _observation(policy):
        arrays = policy.arrays()
        # Gym MultiBinary uses int8. Keep the policy/recording representation boolean.
        for key in ("valid", "action_mask"):
            arrays[key] = arrays[key].astype(np.int8)
        return arrays

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("this decision environment has no reset options")
        super().reset(seed=seed)
        policy = self.session.reset(seed)
        return self._observation(policy), {"tick": self.session.observe().snapshot.tick}

    def action_masks(self):
        return np.asarray(self.session.action_masks(), dtype=bool)

    def step(self, action):
        obs, ended, truncated, info = self.advance_unscored(action)
        reward = self.session.last["reward"]
        if reward["errors"] or reward["value"] is None or not np.isfinite(reward["value"]):
            raise RuntimeError(f"incomplete reward for {self.session.last['decision_id']}: {reward['errors']}")
        return obs, reward["value"], ended, truncated, dict(info, components=dict(reward["components"]))

    def advance_unscored(self, action):
        from .decision import ORDER
        if self.session.phase != Phase.RUNNING:
            raise RuntimeError("reset before stepping this environment")
        mask = self.action_masks()
        if not self.action_space.contains(action) or (mask.any() and not mask[action]):
            raise ValueError("invalid action")
        row = self.session.decide(ORDER[action] if mask.any() else None)
        info = dict(tick=row["end"], ticks=row["ticks"], result=row["result"])
        if self.include_ids:
            info["decision_id"] = row["decision_id"]
        return self._observation(self.session.policy()), row["terminated"], row["truncated"], info

    def close(self):
        self.session.close()
