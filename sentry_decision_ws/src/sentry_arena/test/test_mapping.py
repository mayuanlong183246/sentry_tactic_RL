from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from mapping import Sampler, control_degree, field_position, fields, uint


def observation(team="red"):
    enemy = "blue" if team == "red" else "red"
    return {"season": "2027", "time": 0, "team": team, "remaining": 419.9,
            "arena": {"name": "rmuc2027", "width": 28, "height": 15},
            "enemies": [{"id": enemy + "-7", "x": 99999}],
            "robots": [{"id": team + "-7", "hp": 400, "ammo": 80, "x": 1, "y": 2, "power_w": 200}],
            "referee": {"status": "running", "robots": [
                {"id": team + "-1", "team": team, "hp": 0, "alive": True},
                {"id": enemy + "-7", "team": enemy, "hp": 99999}],
                "control": {"red": 2.1, "blue": .4}, "positions": {"red_base": {
                    "controller": "red", "control": "full", "progress": 5}},
                "bases": {"red": {"hp": 9000}, "blue": {"hp": 8999.5}}}}


def test_whitelist_and_receiver_relative_fields():
    mask, values = Sampler().update(observation("blue"))
    assert mask == 0x1FF
    assert {r["robot_id"]: r["hp"] for r in values["robots"]} == {101: 0, 103: None, 104: None, 107: None}
    assert [s["hp"] for s in values["structures"]] == [9000, 9000, None, None]
    assert values["areas"][0]["control"] == 2
    assert values["stage_remaining_s"] == 420
    assert values["game_type"] == 1
    assert not set(values) & {"is_firing", "enemies", "power_w", "chassis_power_limit"}
    assert next(r["position"] for r in values["robots"] if r["robot_id"] == 107) == {
        "frame_id": "rmuc_2027_field", "x": 27, "y": 13}
    assert [t["control_degree"] for t in values["teams"]] == [2, 0]
    assert fields(observation(), 6)["areas"][0]["control"] == 0
    assert values["sentry"]["posture_enhanced"] is None


def test_structure_status_uses_current_raw_2027_referee_hp():
    from sentry_interfaces.msg import Sample, StructureState
    from sentry_arena.translation import update

    for team in ("red", "blue"):
        obs = observation(team)
        obs["api_version"] = 3
        obs["referee"]["outposts"] = {"blue": {"hp": 0.49, "ever_destroyed": True}, "red": {"hp": 0.0}}
        # The top-level view and historical flag cannot override current referee HP.
        obs["outposts"] = {"blue": {"hp": 0}, "red": {"hp": 500}}
        values = fields(obs, 1)
        wire = {"kind": 1, "session": "current", "seconds": 10, "sequence": 1, "lifecycle": 1,
                "own_team": team, "mask": 2, "values": values}
        rows = {row.structure_id: row for row in update(wire).values.structures}
        for index, expected in ((StructureState.RED_OUTPOST, StructureState.DESTROYED),
                                (StructureState.BLUE_OUTPOST, StructureState.OPERATIONAL)):
            fact = rows[index].operational_status
            assert rows[index].hp.value == 0
            assert (fact.value, fact.sample.status) == (expected, Sample.VALID)
            assert (fact.sample.source, fact.sample.origin, fact.sample.protocol_command) == (
                Sample.ARENA, Sample.ORIGIN_ARENA, 0)

        red = obs["referee"]["outposts"]["red"]
        red.update(hp=500.0, ever_destroyed=True, owner=team)
        assert fields(obs, 1)["structures"][2]["operational_status"] == StructureState.OPERATIONAL
        red["hp"] = 65536
        assert fields(obs, 1)["structures"][2] == {"structure_id": StructureState.RED_OUTPOST,
                                                  "hp": "invalid", "operational_status": StructureState.OPERATIONAL}
        for bad in (None, True, -1, float("inf"), float("nan"), "0"):
            red["hp"] = bad
            assert fields(obs, 1)["structures"][2]["operational_status"] == "invalid"
        del red["hp"]
        assert fields(obs, 1)["structures"][2]["operational_status"] is None
        obs["api_version"] = 2
        assert all(row["operational_status"] == "unavailable" for row in fields(obs, 1)["structures"])


def test_group_cadence_and_invalid_values():
    obs, sampler = observation(), Sampler()
    samples = [0] * 9
    for tick in range(100):
        obs["time"] = tick / 10
        mask, _ = sampler.update(obs)
        samples = [n + bool(mask & (1 << i)) for i, n in enumerate(samples)]
        assert sampler.update(obs) == (0, {})
    assert samples == [10, 30, 100, 100, 100, 100, 100, 10, 10]
    assert all(uint(v) == "invalid" for v in (True, -1, float("nan"), float("inf"), 65536, "1"))
    assert uint(0) == 0


def test_truth_poisoning_does_not_change_whitelist():
    obs = observation(); poisoned = deepcopy(obs)
    poisoned.update(vision={"7": {"enemies": ["blue-7"]}}, fire_requested=True, projectiles=[{"x": 100}])
    poisoned["robots"][0].update(vx=99, last_shot_time=99, fire_requested=True,
                                power_w=999, battery_remaining_wh=999)
    poisoned["referee"]["robots"][-1].update(hp=1, alive=False, x=55, y=55)
    poisoned["teams"] = {"red": {"control": 999}}
    poisoned["positions"] = {"red_base": {"progress": 4, "active": ["blue"]}}
    poisoned["zones"] = {"red_base": {"occupants": ["blue-7"]}}
    poisoned["referee"]["positions"]["red_base"].update(owner="blue", occupants=["blue-7"])
    poisoned["referee"]["events"] = [{"type": "shot", "robot": "red-7"}]
    assert Sampler().update(obs) == Sampler().update(poisoned)


def test_missing_robot_is_not_assumed_to_be_unenhanced():
    obs = observation(); obs["robots"] = []
    assert fields(obs, 5)["sentry"]["posture_enhanced"] is None
    assert "is_firing" not in Sampler().update(obs)[1]


def test_ros_translation_requires_project_frame_and_filters_extra_vision():
    from sentry_interfaces.msg import Sample
    from sentry_arena.translation import update
    message = {"kind": 1, "sequence": 1, "mask": 511, "seconds": 1.,
               "session": "test", "lifecycle": 1, "values": Sampler().update(observation())[1]}
    message["values"].update(is_firing=True, enemies=[{"id": 107, "x": 1}], chassis_power_limit=999)
    typed = update(message)
    assert typed.values.is_firing.sample.status == 0
    assert typed.values.chassis_power_limit.sample.status == 0
    assert not hasattr(typed.values, "enemies")
    message["values"]["robots"][0]["position"] = {"x": 1, "y": 2}
    assert update(message).values.robots[0].position.sample.status == Sample.INVALID

def test_cooling_accepts_only_exact_representable_base_rate():
    obs = observation()
    for source, expected in [(30.0, 30), (0, 0), (65535, 65535), (30.5, "invalid"),
                             (True, "invalid"), (65536, "invalid"), (float("nan"), "invalid")]:
        obs["robots"][0].update(cooling_rate=source, cooling_bonus=999, cooling_multiplier=999)
        assert fields(obs, 2)["cooling_per_second"] == expected


def test_own_rune_modes_come_from_public_status_not_targets():
    for team, other in (("red", "blue"), ("blue", "red")):
        obs = observation(team)
        obs["runes"] = {other: {"mode": "large", "status": "active"}}

        def states():
            return {m["mechanism_id"]: m["state"] for m in fields(obs, 6)["mechanisms"]}

        assert (states()[2], states()[3]) == (None, None)
        for mode, status, expected in [
            ("small", "idle", (0, 0)), ("small", "active", (1, 0)),
            ("large", "activating", (0, 2)), ("large", "active", (0, 1)),
            ("small", "corrupt", ("invalid", "invalid")),
        ]:
            obs["runes"][team] = {"mode": mode, "status": status, "targets": []}
            current = states()
            assert (current[2], current[3]) == expected
            assert current[1] == "unavailable"


def test_transport_identity_and_control_remain_source_constrained():
    from sentry_arena.translation import update
    obs = observation("blue")
    obs["referee"]["control"] = {"red": 65535.0, "blue": 0.25}
    mask, values = Sampler().update(obs)
    message = {"kind": 1, "sequence": 1, "mask": mask, "seconds": 0.,
               "session": "blue", "lifecycle": 1, "own_team": "blue", "values": values}
    typed = update(message)
    assert typed.self_robot_id == 107 and typed.own_team == 2
    assert [(t.team_id, t.control_degree.value, t.control_degree.sample.status)
            for t in typed.values.teams] == [(1, 65535, 1), (2, 0, 1)]


def test_control_integer_projection_boundaries_and_stage():
    for raw, expected in [(0, 0), (.05, 0), (.95, 0), (1., 1), (1.99, 1),
                          (2., 2), (3.85, 3), (10.99, 10), (65535, 65535), (None, None)]:
        assert control_degree(raw) == expected
    for raw in (65535.01, 65536, -0.01, -1, float("nan"), float("inf"),
                -float("inf"), False, "3"):
        assert control_degree(raw) == "invalid"
    for team in ("red", "blue"):
        obs = observation(team)
        for phase in ("ready", "finished"):
            obs["referee"]["status"] = phase
            assert all(r["control_degree"] is None for r in fields(obs, 1)["teams"])


def test_arena_four_corners_landmarks_and_invalid_coordinates():
    import json
    from pytest import approx
    config = Path(__file__).resolve().parents[4] / "config/rules.json"
    layout = json.loads(config.read_text())["maps"]["rmuc2027"]
    corners = [((0, 0), (28, 15)), ((28, 0), (0, 15)),
               ((0, 15), (28, 0)), ((28, 15), (0, 0))]
    landmarks = [(layout["bases"]["red"], (25.589, 7.5)),
                 (layout["bases"]["blue"], (2.411, 7.5)),
                 (layout["outposts"]["red"], (17.024, 3.6)),
                 (layout["outposts"]["blue"], (10.976, 11.4))]
    for (x, y), expected in corners + landmarks:
        value = field_position({"x": x, "y": y}, layout)
        assert (value["x"], value["y"]) == approx(expected)
        assert value["frame_id"] == "rmuc_2027_field"
    for axis, bad in (("x", -0.01), ("x", 28.01), ("y", -1), ("y", 15.01),
                      ("x", float("nan")), ("y", float("inf")), ("x", True)):
        robot = {"x": 1, "y": 1}
        robot[axis] = bad
        assert field_position(robot, layout) == "invalid"
    assert field_position({"x": 2}, layout) is None
    assert field_position({"x": 2, "y": 2}, {**layout, "width": 27}) is None


def test_position_uses_only_own_1_3_4_7_robot_observation():
    for team, offset, enemy in (("red", 0, "blue"), ("blue", 100, "red")):
        obs = observation(team)
        obs["robots"] = [{"id": f"{team}-{i}", "x": i, "y": 2} for i in (1, 3, 4, 7, 6)]
        obs["robots"].append({"id": f"{enemy}-1", "x": 22, "y": 11})
        assert {r["robot_id"]: (r["position"]["x"], r["position"]["y"])
                for r in Sampler().update(obs)[1]["robots"]} == {
                    offset+i: (28-i, 13) for i in (1, 3, 4, 7)}
        obs["robots"] = []
        assert all(r["position"] is None for r in fields(obs, 8)["positions"])


def test_review_arena_provenance_and_no_radar_hp_truth_synthetic():
    from sentry_arena.translation import update
    from sentry_interfaces.msg import Sample
    obs = observation()
    mask, values = Sampler().update(obs)
    values["enemy_robot_hp"] = [{"robot_id": 107, "hp": 500}]
    typed = update(dict(kind=1, sequence=1, mask=mask, seconds=0., session="s",
                        lifecycle=1, own_team="red", values=values))
    assert typed.values.enemy_robot_hp == []
    assert typed.values.self_hp.sample.origin == Sample.ORIGIN_ARENA
    assert typed.values.self_hp.sample.protocol_command == 0


def complete_observation():
    import json
    obs = observation()
    obs['api_version'] = 3
    obs['robots'][0].update(team='red', slot=7, role='sentry', max_hp=400, heat=0,
        max_heat=260, cooling_rate=30., cooling_multiplier=3., cooling_bonus=0.,
        power_limit=50., alive=True, defense_buff=.5, vulnerability=.25,
        overheated=False, heat_permanent_lock=False, posture='attack')
    rules = json.loads((Path(__file__).resolve().parents[4]/'config/rules.json').read_text())['rulebook_2027']
    return obs, rules


def test_v4_explicit_serde_defaults_and_malformed_arrays():
    obs, rules = complete_observation()
    s = fields(obs, 5, rules)['sentry']
    assert s['posture_enhanced'] is False
    assert [s[k] for k in ('attack_remaining_s', 'defence_remaining_s', 'move_remaining_s')] == [180]*3
    assert s['enhanced_attack_remaining_s'] == 15
    obs['robots'][0]['posture_time'] = [179.99, 180., 182.]
    obs['robots'][0]['posture_enhanced_time'] = [14.9, 15., 16.]
    s = fields(obs, 5, rules)['sentry']
    assert [s[k] for k in ('attack_remaining_s', 'defence_remaining_s', 'move_remaining_s')] == [1,0,0]
    assert [s[k] for k in ('enhanced_attack_remaining_s', 'enhanced_defence_remaining_s', 'enhanced_move_remaining_s')] == [1,0,0]
    for malformed in ([0, 0], [0, True, 0], [0, float('nan'), 0], None, 'zero'):
        obs['robots'][0]['posture_time'] = malformed
        expected = 'invalid'
        assert fields(obs, 5, rules)['sentry']['attack_remaining_s'] == expected
    obs['robots'] = []
    assert all(v is None for v in fields(obs, 5, rules)['sentry'].values())


def test_v4_actual_attributes_and_lock_semantics():
    from pytest import approx
    obs, rules = complete_observation(); r = obs['robots'][0]
    for posture, multiplier, bonus, expected in [('attack', 3., 75., 105.),
            ('attack', 5., 75., 150.), ('defense', 5., 75., 50.), ('move', 1., 0., 10.)]:
        r.update(posture=posture, cooling_multiplier=multiplier, cooling_bonus=bonus)
        result = fields(obs, 5, rules)
        assert result['effective_cooling_per_second'] == approx(expected)
        assert result['incoming_damage_multiplier'] == approx(.75)
        assert result['effective_chassis_power_limit_w'] == 50.
    r['alive'] = False
    assert fields(obs, 5, rules)['effective_chassis_power_limit_w'] == 'unavailable'
    for overheated, permanent, expected in [(False, False, False), (True,False,True), (False,True,True), (True,True,True)]:
        r.update(overheated=overheated, heat_permanent_lock=permanent)
        assert fields(obs, 3)['heat_locked'] is expected
    del r['heat_permanent_lock']
    assert fields(obs, 3)['heat_locked'] is None
    r['overheated'] = 1
    assert fields(obs, 3)['heat_locked'] == 'invalid'


def test_v4_duplicate_collections_are_invalid_without_picking_a_row():
    obs, rules = complete_observation()
    obs['referee']['robots'] += [deepcopy(obs['referee']['robots'][0])]
    result = fields(obs, 1, rules)
    assert all(r['hp'] == 'invalid' for r in result['robots'])
    assert result['teams'][0]['control_degree'] == 2
    obs['robots'] += [deepcopy(obs['robots'][0])]
    assert all(v == 'invalid' for v in fields(obs, 2, rules).values())
    assert all(v == 'invalid' for v in fields(obs, 5, rules)['sentry'].values())
    assert all(r['position'] == 'invalid' for r in fields(obs, 8)['positions'])


def test_v4_phase_transition_and_resume_force_all_groups_on_new_tick():
    obs, rules = complete_observation(); sampler = Sampler(rules)
    obs['referee']['status'] = 'ready'; assert sampler.update(obs)[1]['phase'] == 0
    obs['time'] = .1; obs['referee']['status'] = 'running'
    mask, values = sampler.update(obs)
    assert mask & 1 and values['phase'] == 4 and values['stage_remaining_s'] == 420
    sampler.resume(); assert sampler.update(obs) == (0, {})
    obs['time'] = .2; assert sampler.update(obs)[0] == 511
    assert sampler.update({**obs, 'time': .1}) == (0, {})


def test_v4_shared_geometry_matches_public_arena_and_is_owned_by_interfaces():
    import importlib.util
    path = Path(__file__).resolve().parents[3]/'tools/export_field_geometry.py'
    spec = importlib.util.spec_from_file_location('field_geometry', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    import json
    assert json.loads(module.TARGET.read_text()) == module.geometry()
    assert len(module.geometry()['areas']) == 4
    assert all(len(area['zones']) == 2 for area in module.geometry()['areas'])


def test_v4_illegal_identity_and_reordered_ids():
    obs, rules = complete_observation()
    obs['robots'] += [{'id': 'red-3', 'team': 'red', 'slot': 3, 'x': 3., 'y': 4.}]
    expected = Sampler(rules).update(obs)
    obs['robots'].reverse()
    assert Sampler(rules).update(obs) == expected
    for bad in ({'id': 'red-3', 'team': 'blue'}, {'id': 'red-3', 'slot': 4}, {'id': 'red-999'}):
        obs['robots'][0] = bad
        assert fields(obs, 7)['positions'][0]['position'] == 'invalid'


def test_v4_absent_null_and_explicit_unavailable_are_distinct():
    obs, rules = complete_observation(); r = obs['robots'][0]
    del r['hp']; assert fields(obs, 2)['self_hp'] is None
    r['hp'] = None; assert fields(obs, 2)['self_hp'] == 'invalid'
    r['x'] = None; assert fields(obs, 7)['positions'][0]['position'] == 'invalid'
    r['posture_enhanced'] = None
    assert fields(obs, 5, rules)['sentry']['posture_enhanced'] == 'invalid'
    r['alive'] = False
    assert fields(obs, 5, rules)['effective_chassis_power_limit_w'] == 'unavailable'


def test_absolute_area_facts_for_each_observer_and_complete_active_list():
    from sentry_interfaces.msg import AreaState, BattlefieldState as State, Sample
    from sentry_arena.translation import update
    from mapping import AREAS

    obs, rules = complete_observation()
    assert rules["control"]["capture_s"] == AreaState.ARENA_TRANSITION_THRESHOLD_S
    positions = {
        "blue_outpost": {"controller": "red", "control": "temporary", "active": ["blue", "red"], "progress": 2.75},
        "red_outpost": {"controller": "blue", "control": "full", "active": ["blue"], "progress": 0.05},
        "blue_base": {"controller": "blue", "control": "full", "active": [], "progress": 0.0},
        "red_base": {"controller": "blue", "control": "temporary", "active": ["red"], "progress": 4.95},
    }
    obs["referee"]["positions"] = positions
    for team in ("red", "blue"):
        obs["team"] = team
        values = fields(obs, 6, rules)
        message = update({"kind": 1, "sequence": 1, "seconds": 0., "session": "areas", "lifecycle": 1,
                          "mask": 1 << 6, "own_team": team, "values": values})
        for row in message.values.areas:
            raw = positions[AREAS[row.area_id - 1]]
            level = AreaState.FULL if raw["control"] == "full" else AreaState.TEMPORARY
            assert row.control.value == (level if raw["controller"] == team else AreaState.NOT_CONTROLLED)
            assert row.controller_team.value == (State.RED if raw["controller"] == "red" else State.BLUE)
            assert row.control_level.value == level
            assert row.red_active.value == ("red" in raw["active"])
            assert row.blue_active.value == ("blue" in raw["active"])
            assert row.transition_progress_s.value == raw["progress"]
            for fact in (row.control, row.controller_team, row.control_level, row.red_active,
                         row.blue_active, row.transition_progress_s):
                assert (fact.sample.status, fact.sample.source, fact.sample.origin, fact.sample.protocol_command) == (
                    Sample.VALID, Sample.ARENA, Sample.ORIGIN_ARENA, 0)


def test_area_missing_malformed_and_independent_fields():
    obs, rules = complete_observation()
    area = obs["referee"]["positions"]["red_base"]

    def row():
        return fields(obs, 6, rules)["areas"][0]

    area.clear()
    obs["positions"] = {"red_base": {"controller": "red", "control": "full", "active": [], "progress": 0.}}
    assert all(v is None for k, v in row().items() if k != "area_id")
    area["controller"] = "blue"
    assert row()["controller_team"] == 2 and row()["control_level"] is None and row()["control"] is None
    area["controller"] = None
    area["control"] = "temporary"
    assert row()["controller_team"] == row()["control"] == "invalid" and row()["control_level"] == 1
    area["controller"] = "neutral"
    area["control"] = "unknown"
    assert row()["controller_team"] == row()["control_level"] == "invalid"
    area["progress"] = 1.25
    for bad in (None, False, "red", ["red", "red"], ["green"], ["blue", None], [{}]):
        area["active"] = bad
        assert row()["red_active"] == row()["blue_active"] == "invalid"
        assert row()["transition_progress_s"] == 1.25
    area["active"] = []
    for bad in (None, True, "0", -0.01, 5. - 1e-8, 5., 5.1, float("inf"), float("nan")):
        area["progress"] = bad
        assert row()["transition_progress_s"] == "invalid"
        assert row()["red_active"] is False and row()["blue_active"] is False
    del area["progress"]
    assert row()["transition_progress_s"] is None
    area["progress"] = 2.
    assert fields(obs, 6, {})["areas"][0]["transition_progress_s"] is None
    for bad in (None, [], "not an object"):
        obs["referee"]["positions"]["red_base"] = bad
        assert all(v == "invalid" for k, v in row().items() if k != "area_id")
    del obs["referee"]["positions"]["red_base"]
    assert all(v is None for k, v in row().items() if k != "area_id")
    obs["referee"]["positions"] = None
    assert all(v == "invalid" for k, v in row().items() if k != "area_id")
