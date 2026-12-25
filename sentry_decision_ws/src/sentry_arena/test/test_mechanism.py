from sentry_interfaces.msg import MechanismFeedback

from sentry_arena.folding_catalog import folding_catalog
from sentry_arena.mechanism import feedback_state


def test_feedback_is_measured_native_progress():
    raw = {"alive": True, "transform_allowed": True}
    assert feedback_state({**raw, "transform_progress": 0}) == MechanismFeedback.EXPANDED
    assert feedback_state({**raw, "transform_progress": .75}) == MechanismFeedback.MOVING
    assert feedback_state({**raw, "transform_progress": 1}) == MechanismFeedback.RETRACTED
    assert feedback_state({**raw, "transform_progress": float("nan")}) == MechanismFeedback.UNKNOWN
    assert feedback_state({**raw, "transform_progress": 1, "transform_allowed": False}) == MechanismFeedback.UNKNOWN


def test_practice_catalog_leaves_map_stock_profiles_and_input_intact():
    donor = {"slot": 2732, "transform_allowed": True, "role": "infantry", "folded_height_m": .25}
    sentry = {"slot": 2771, "role": "sentry", "transform_allowed": False, "seasons": {"2027": {"legal": True}}}
    canonical = {"robot_designs": {"2732": donor, "2771": sentry},
                 "seasons": {"2027": {"default_lineup": {"7": 2771}}}, "maps": {"rmuc2027": {"width": 28}}}
    practice = folding_catalog(canonical)
    assert set(canonical["robot_designs"]) == {"2732", "2771"}
    assert practice["maps"] == canonical["maps"]
    assert practice["robot_designs"]["2771"] == sentry
    assert practice["robot_designs"]["2773"]["folded_height_m"] == donor["folded_height_m"]
    assert practice["robot_designs"]["2773"]["role"] == sentry["role"]
    assert practice["robot_designs"]["2773"]["transform_allowed"] is True
    assert practice["seasons"]["2027"]["default_lineup"]["7"] == 2773
