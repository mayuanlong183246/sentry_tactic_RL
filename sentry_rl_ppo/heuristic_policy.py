"""Use the authorized state and legal actions at the current decision boundary."""
from sentry_rl.decision import ORDER


class HeuristicSentryPolicy:
    def predict(self, obs, action_mask=None, *, allow_recovery=True):
        if isinstance(obs, dict):  # Raw DecisionGymEnv callers have no card clocks or weakness flag.
            mask = obs["action_mask"] if action_mask is None else obs["action_mask"] & action_mask
            hp = obs["continuous"][2] if obs["valid"][2] else 1.
            full = obs["valid"][34] and obs["discrete"][12]
            if allow_recovery and hp < .20:
                choices = ("R02", "D01") if full else ("R01",)
            elif not full:
                choices = ("D01", "D02")
            elif allow_recovery and hp < .45 and mask[ORDER.index("R02")]:
                choices = ("R02",)
            else:
                choices = ("A01", "A02")
        else:
            mask = action_mask
            hp, ammo, own, enemy = obs[2], obs[3], obs[26], obs[27]
            weak, _, home_clock, enemy_clock, cover, _ = obs[45:51]
            current = next((a for a, flag in zip(ORDER, obs[33:45]) if flag), None)
            on_full_enemy = enemy == 1. and current == "A01"
            contesting_enemy = enemy > 0 or (current in ("A01", "A02") and enemy_clock >= .4)
            home_lost = own < 0 and home_clock == 0. and not cover
            # Low ammo alone must not divert the sentry to an outpost without ammunition.
            if allow_recovery and weak:
                choices = ("A01",) if on_full_enemy else (("R02", "D01") if own == 1. else ("R01",))
            elif allow_recovery and hp < .24 and not on_full_enemy and own == 1.:
                choices = ("R02", "D01")
            elif home_lost and not contesting_enemy:
                choices = ("D03", "D02", "D01", "D04")
            else:
                choices = ("A01", "A02")
        for key in choices + ORDER:
            i = ORDER.index(key)
            if mask[i]:
                return i
        raise ValueError("no legal action")
