"""The sole approved configuration delta for isolated folding practice."""
from copy import deepcopy
import hashlib
import json


FOLDING_MODEL = 2773
PHYSICAL_DONOR_MODEL = 2732
STOCK_SENTRY_MODEL = 2771


def folding_catalog(canonical):
    """Keep 2732 geometry/drivetrain and use the native sentry referee role."""
    catalog = deepcopy(canonical)
    designs = catalog["robot_designs"]
    donor = designs[str(PHYSICAL_DONOR_MODEL)]
    stock_sentry = designs[str(STOCK_SENTRY_MODEL)]
    if (donor.get("transform_allowed") is not True or str(FOLDING_MODEL) in designs
            or stock_sentry.get("role") != "sentry"):
        raise ValueError("Arena folding practice profile prerequisites changed")
    designs[str(FOLDING_MODEL)] = {
        **deepcopy(donor), "slot": FOLDING_MODEL, "role": stock_sentry["role"],
        "name": "S27-T 折叠哨兵（仿真训练）", "name_en": "S27-T Folding Sentry (Simulation Practice)",
        "seasons": deepcopy(stock_sentry["seasons"]),
    }
    catalog["seasons"]["2027"]["default_lineup"]["7"] = FOLDING_MODEL
    return catalog


def validate_folding_practice(canonical_root, practice_root):
    canonical = canonical_root / "config/rules.json"
    rules = practice_root / "config/rules.json"
    binary = practice_root / "simulation/target/release/rmuc-sim"
    expected = folding_catalog(json.loads(canonical.read_text()))
    if json.loads(rules.read_text()) != expected:
        raise ValueError("Folding practice catalog changes more than the declared slot-7 profile")
    provenance = json.loads((practice_root / "folding_practice.json").read_text())
    tracked = {"canonical_rules_sha256": canonical, "practice_rules_sha256": rules,
               "practice_engine_sha256": binary,
               "canonical_physics_sha256": canonical_root / "simulation/src/physics.rs",
               "practice_physics_sha256": practice_root / "simulation/src/physics.rs"}
    digests = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in tracked.items()}
    if (any(provenance.get(key) != value for key, value in digests.items())
            or digests["canonical_physics_sha256"] != digests["practice_physics_sha256"]):
        raise ValueError("Folding practice runtime provenance or physics source does not match")
    return binary
