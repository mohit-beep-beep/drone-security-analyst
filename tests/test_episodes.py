"""Episode dedup (B01-B03 keyed by region + cooldown), track-age gating, group detection."""
import json
from db import store
from tests.conftest import run, person, alerts


def events(pipe, etype):
    return [e for e in store.q_events(pipe.con) if e["event_type"] == etype]


def test_id_switch_same_region_updates_open_alert(make_pipe):
    p = make_pipe("00:30:00")
    # same spot, tracker switches id 7 -> 8 after 20s (classic fragmentation)
    run(p, 40, lambda ts: [person(tid=7)] if ts < 20 else [person(tid=8)])
    p.finish()
    a = alerts(p, "B02")
    assert len(a) == 1
    assert json.loads(a[0]["track_ids"]) == [7, 8] and a[0]["n_updates"] == 1
    assert a[0]["last_video_ts"] > 30  # episode end persisted on close


def test_new_episode_after_cooldown(make_pipe):
    p = make_pipe("00:30:00")
    run(p, 110, lambda ts: [person(tid=7)] if ts < 10 else ([person(tid=8)] if ts > 100 else []))
    assert len(alerts(p, "B02")) == 2


def test_different_regions_are_separate_episodes(make_pipe):
    p = make_pipe("00:30:00")
    run(p, 10, lambda ts: [person(tid=7, x=200, y=200), person(tid=8, x=1700, y=900)])
    a = alerts(p, "B02")
    assert len(a) == 2 and {x["region"] for x in a} == {"top-left", "bottom-right"}


def test_walker_crossing_regions_stays_one_episode(make_pipe):
    p = make_pipe("00:30:00")
    run(p, 30, lambda ts: [person(tid=7, x=100 + ts * 55)])  # left -> right across 3 grid cells
    assert len(alerts(p, "B02")) == 1


def test_b01_two_loiterers_same_region_one_alert(make_pipe):
    p = make_pipe("14:00:00")
    run(p, 80, lambda ts: [person(tid=7, x=900), person(tid=8, x=1100)])
    a = alerts(p, "B01")
    assert len(a) == 1 and sorted(json.loads(a[0]["track_ids"])) == [7, 8]


def test_short_track_is_gated(make_pipe):
    p = make_pipe("00:30:00")
    run(p, 10, lambda ts: [person(tid=7)] if ts < 1.5 else [])  # 1.5s < min_track_age_s
    assert alerts(p) == [] and events(p, "enter") == [] and events(p, "exit") == []


def test_group_formed_and_dispersed(make_pipe):
    p = make_pipe()
    run(p, 15, lambda ts: [person(tid=7, x=900), person(tid=8, x=1000)] if ts < 10 else [])
    p.finish()
    assert len(events(p, "group_formed")) == 1 and len(events(p, "group_dispersed")) == 1


def test_group_survives_id_switch(make_pipe):
    p = make_pipe()
    run(p, 20, lambda ts: [person(tid=7, x=900), person(tid=8 if ts < 10 else 9, x=1000)])
    assert len(events(p, "group_formed")) == 1


def test_far_apart_is_not_group(make_pipe):
    p = make_pipe()
    run(p, 15, lambda ts: [person(tid=7, x=200), person(tid=8, x=1700)])
    assert events(p, "group_formed") == []
