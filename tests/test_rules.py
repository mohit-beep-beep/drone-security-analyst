import json
from tests.conftest import run, person, car, alerts


def test_b01_fires_for_70s_stationary_person(make_pipe):
    p = make_pipe()
    run(p, 70, lambda ts: [person()])
    a = alerts(p, "B01")
    assert len(a) == 1 and a[0]["track_id"] == 7 and a[0]["severity"] == "medium"
    assert 1 <= len(json.loads(a[0]["evidence_frames"])) <= 3


def test_b01_not_for_30s(make_pipe):
    p = make_pipe()
    run(p, 30, lambda ts: [person()])
    assert alerts(p, "B01") == []


def test_b01_not_when_moving(make_pipe):
    p = make_pipe()
    run(p, 70, lambda ts: [person(x=200 + ts * 20)])  # walking ~20px/s on a 200px-tall person
    assert alerts(p, "B01") == []


def test_b02_after_hours(make_pipe):
    p = make_pipe("00:30:00")
    run(p, 5, lambda ts: [person()])
    a = alerts(p, "B02")
    assert len(a) == 1 and a[0]["severity"] == "high" and a[0]["sim_time"].startswith("00:30")


def test_b02_daytime_no_alert(make_pipe):
    p = make_pipe("14:00:00")
    run(p, 5, lambda ts: [person()])
    assert alerts(p, "B02") == []


def test_b02_wraps_midnight(make_pipe):
    p = make_pipe("23:59:00")
    run(p, 5, lambda ts: [person()])
    assert len(alerts(p, "B02")) == 1


def test_alert_not_duplicated_across_frames(make_pipe):
    p = make_pipe("00:30:00")
    run(p, 90, lambda ts: [person()])
    assert len(alerts(p, "B02")) == 1
    assert len(alerts(p, "B01")) == 1


def test_b06_obstruction(make_pipe):
    p = make_pipe()
    run(p, 20, lambda ts: [], quality=(120.0, 300.0))
    for i in range(100, 130):  # 6s of dark, blurry frames
        p.step(i, i / 5, [], quality=(10.0, 5.0))
    a = alerts(p, "B06")
    assert len(a) == 1 and a[0]["severity"] == "high"


def test_b06_short_dip_ignored(make_pipe):
    p = make_pipe()
    run(p, 20, lambda ts: [], quality=(120.0, 300.0))
    for i in range(100, 105):  # 1s dip
        p.step(i, i / 5, [], quality=(10.0, 5.0))
    assert alerts(p, "B06") == []


def test_b03_person_near_parked_car(make_pipe):
    p = make_pipe()
    run(p, 50, lambda ts: [car(), person(x=620, y=700)])
    assert len(alerts(p, "B03")) == 1


def test_b04_returning_vehicle(make_pipe):
    p = make_pipe()
    run(p, 10, lambda ts: [car(tid=3)] if ts < 3 else [])
    for i in range(50, 65):  # 3s, past min_track_age_s
        p.step(i, i / 5, [car(tid=9)], quality=(120.0, 300.0))
    a = alerts(p, "B04")
    assert len(a) == 1 and "candidate" in a[0]["message"]


def test_b04_long_stop(make_pipe):
    p = make_pipe()
    run(p, 130, lambda ts: [car()])
    assert len(alerts(p, "B04")) == 1


def test_b05_fast_person(make_pipe):
    p = make_pipe()
    run(p, 6, lambda ts: [person(x=100 + ts * 600)])  # 3 body-heights/s
    assert len(alerts(p, "B05")) == 1


def test_telemetry_rules(make_pipe):
    p = make_pipe()
    p.tel.cfg["battery_start"], p.tel.cfg["drain_per_min"] = 20.5, 60  # drops below 20 within seconds
    run(p, 5, lambda ts: [])
    assert len(alerts(p, "T01")) == 1


def test_tracking_only_frames_not_indexed(make_pipe):
    """15 fps tracking / 5 fps index: only every 3rd frame is written, but tracks still see all frames."""
    p = make_pipe("00:30:00")
    for i in range(15 * 10):  # 10 s at 15 fps
        p.step(i, i / 15, [person()], quality=(120.0, 300.0), index=(i % 3 == 0))
    n_frames = p.con.execute("select count(*) from frames").fetchone()[0]
    n_dets = p.con.execute("select count(*) from detections").fetchone()[0]
    assert n_frames == 50 and n_dets == 50
    assert len(p.tm.active[7].hist) > 30          # history uses all tracked frames (keep_s window)
    assert len(alerts(p, "B02")) == 1
