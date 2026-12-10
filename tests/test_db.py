import json
from db import store


def test_queries():
    con = store.connect(":memory:")
    f1 = store.insert_frame(con, dict(frame_idx=0, video_ts=0.0, sim_time="23:57:00", n_persons=1))
    f2 = store.insert_frame(con, dict(frame_idx=5, video_ts=1.0, sim_time="23:57:01", n_vehicles=1))
    store.insert_detection(con, f1, dict(track_id=1, class_name="person", conf=.9, bbox=(0, 0, 10, 20), cx=5, cy=10))
    store.insert_detection(con, f2, dict(track_id=2, class_name="car", conf=.8, bbox=(0, 0, 50, 20), cx=25, cy=10, color="white"))
    store.insert_alert(con, "23:57:01", 1.0, "B02", "high", 1, "msg", [f1])
    assert [r["track_id"] for r in store.q_by_class(con, "car")] == [2]
    assert [r["frame_id"] for r in store.q_by_track(con, 1)] == [f1]
    assert len(store.q_by_time(con, "23:57:00", "23:57:00")) == 1
    assert len(store.q_by_time(con, "23:57:00", "23:58:00")) == 2
    assert json.loads(store.q_alerts(con)[0]["evidence_frames"]) == [f1]
