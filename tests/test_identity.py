"""Online identity linking: B01's stationary clock and B03's person/vehicle timer survive tracker id switches."""
from db import store
from tests.conftest import run, person, car, alerts


def b01_time(p):
    a = alerts(p, "B01")
    return a[0]["video_ts"] if a else None


def test_b01_clock_survives_id_switch(make_pipe):
    p = make_pipe()
    # standing still the whole time; tracker switches 7 -> 8 at 40 s (1 s dropout)
    run(p, 90, lambda ts: [person(tid=7)] if ts < 40 else ([person(tid=8)] if ts >= 41 else []))
    t = b01_time(p)
    assert t is not None and t < 65  # was ~41 + 2 (confirm) + 60 = 103 s before identity linking
    ev = [e["message"] for e in store.q_events(p.con) if e["event_type"] == "relinked"]
    assert len(ev) == 1 and "#8 continues Person #7" in ev[0]


def test_no_link_when_far_apart(make_pipe):
    p = make_pipe()
    run(p, 70, lambda ts: [person(tid=7, x=200)] if ts < 30 else ([person(tid=8, x=1700)] if ts >= 31 else []))
    assert b01_time(p) is None  # #8 stands only ~39 s; it must not inherit #7's clock
    assert not [e for e in store.q_events(p.con) if e["event_type"] == "relinked"]


def test_moving_predecessor_gives_no_clock(make_pipe):
    p = make_pipe()
    # #7 is still walking (20 px/s) when the tracker switches; #8 then stands ~50 s -> no 60 s loiter yet
    run(p, 82, lambda ts: [person(tid=7, x=300 + ts * 20)] if ts < 30
        else ([person(tid=8, x=900)] if ts >= 31 else []))
    assert b01_time(p) is None


def test_stood_before_switch_keeps_clock(make_pipe):
    p = make_pipe()
    # #7 walks, stops at x=900 at 15 s, stands; switch to #8 at 30 s -> clock from ~15 s, alert ~75 s
    run(p, 82, lambda ts: [person(tid=7, x=min(900, 300 + ts * 40))] if ts < 30
        else ([person(tid=8, x=900)] if ts >= 31 else []))
    assert 70 < b01_time(p) < 80


def test_concurrent_people_are_not_linked(make_pipe):
    p = make_pipe()
    run(p, 20, lambda ts: [person(tid=7, x=900)] + ([person(tid=8, x=950)] if ts > 5 else []))
    assert not [e for e in store.q_events(p.con) if e["event_type"] == "relinked"]


def test_b03_timer_survives_id_switch(make_pipe):
    p = make_pipe()
    # person next to a parked car; tracker switches the person 7 -> 8 at 20 s
    run(p, 45, lambda ts: [car()] + ([person(tid=7, x=620, y=700)] if ts < 20 else
                                     ([person(tid=8, x=620, y=700)] if ts >= 20.6 else [])))
    a = alerts(p, "B03")
    assert len(a) == 1 and a[0]["video_ts"] < 40  # 30 s near_s counted across the switch


def test_vehicles_are_not_linked(make_pipe):
    p = make_pipe()
    run(p, 20, lambda ts: [car(tid=3)] if ts < 3 else ([car(tid=9)] if ts >= 10 else []))
    assert not [e for e in store.q_events(p.con) if e["event_type"] == "relinked"]
    assert len(alerts(p, "B04")) == 1  # returning-vehicle candidate unchanged


def test_stationary_clock_not_carried_across_scene(make_pipe):
    """Regression (VIRAT run 20261210-142841): a link across a 7 s gap moved a 60 s clock to another region."""
    p = make_pipe()
    run(p, 100, lambda ts: [person(tid=7, x=300)] if ts < 40 else ([person(tid=8, x=900)] if ts >= 47 else []))
    links = [e for e in store.q_events(p.con) if e["event_type"] == "relinked"]
    assert len(links) == 1          # identity may continue (walkable in 7 s) ...
    assert alerts(p, "B01") == []   # ... but #8's 60 s count starts fresh (#7 stood 40 s, #8 53 s: neither loiters)


def test_b03_timer_survives_confirmation_gap(make_pipe):
    p = make_pipe()
    # person by the car; tracker drops them for 4 s then a new id must be confirmed (2 s) -> ~6 s unevaluated
    run(p, 50, lambda ts: [car()] + ([person(tid=7, x=620, y=700)] if ts < 15 else
                                     ([person(tid=8, x=620, y=700)] if ts >= 19 else [])))
    a = alerts(p, "B03")
    assert len(a) == 1 and a[0]["video_ts"] < 35


# ---- B03 keyed by vehicle ----
def test_b03_people_taking_turns_at_vehicle_fire(make_pipe):
    """#7 at the car 0-20 s, #8 (different place, not linkable) 18-40 s: nobody alone reaches 30 s, the car does."""
    p = make_pipe()
    run(p, 45, lambda ts: [car()] + ([person(tid=7, x=620, y=700)] if ts < 20 else []) +
        ([person(tid=8, x=200, y=650)] if 18 <= ts < 40 else []))
    a = alerts(p, "B03")
    assert len(a) == 1 and 3 in __import__("json").loads(a[0]["track_ids"]) and "Car #3" in a[0]["message"]


def test_b03_not_for_moving_vehicle(make_pipe):
    p = make_pipe()
    run(p, 45, lambda ts: [car(x=300 + ts * 20), person(tid=7, x=300 + ts * 20 + 200, y=700)])
    assert alerts(p, "B03") == []


def test_b03_resets_after_real_absence(make_pipe):
    p = make_pipe()
    # 20 s at the car, nobody for 15 s (> lost_after_s 6 + false_gap_s 6), 25 s again: never 30 s continuous
    run(p, 60, lambda ts: [car()] + ([person(tid=7, x=620, y=700)] if ts < 20 else
                                     ([person(tid=8, x=620, y=700)] if ts >= 35 else [])))
    assert alerts(p, "B03") == []


def _step_away(ts):
    """Same person at the car, steps out of reach (still tracked) for 4 s at 15-19 s, comes back."""
    x = 1500 if 15 <= ts < 19 else 620
    return [car(), person(tid=7, x=x, y=700)]


def test_b03_false_gap_bridges_short_step_away(make_pipe):
    p = make_pipe()
    run(p, 40, _step_away)
    a = alerts(p, "B03")
    assert len(a) == 1 and a[0]["video_ts"] < 35  # clock kept through the 4 s gap


def test_b03_without_false_gap_resets(make_pipe):
    p = make_pipe()
    p.rules.cfg["B03"]["false_gap_s"] = 0  # previous behaviour / old configs
    run(p, 40, _step_away)
    assert alerts(p, "B03") == []           # restarts at 19 s -> would need until ~49 s


def test_b03_old_configs_keep_per_person_semantics(make_pipe):
    p = make_pipe()
    p.rules.cfg["B03"].pop("key_by")  # a pre-change config snapshot
    run(p, 45, lambda ts: [car()] + ([person(tid=7, x=620, y=700)] if ts < 20 else []) +
        ([person(tid=8, x=200, y=650)] if 18 <= ts < 40 else []))
    assert alerts(p, "B03") == []
