"""Plain sqlite3 helpers, parameterised queries only."""
import json, os, sqlite3

SCHEMA = os.path.join(os.path.dirname(__file__), "schema.sql")


def connect(path, reset=False):
    if reset and path != ":memory:" and os.path.exists(path):
        os.remove(path)
    if path != ":memory:":
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    with open(SCHEMA) as f:
        con.executescript(f.read())
    return con


def connect_readonly(path):
    """Open an existing db without creating or altering anything (safe for legacy / other runs' dbs)."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    con = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def set_meta(con, rows):
    con.executemany("INSERT OR REPLACE INTO run_meta(key, value) VALUES(?, ?)", list(rows.items()))
    con.commit()


def get_meta(con):
    return {k: v for k, v in con.execute("SELECT key, value FROM run_meta")}


def insert_frame(con, f):
    cur = con.execute(
        "INSERT INTO frames(frame_idx,video_ts,sim_time,thumb_path,n_persons,n_vehicles,brightness,sharpness)"
        " VALUES(?,?,?,?,?,?,?,?)",
        (f["frame_idx"], f["video_ts"], f["sim_time"], f.get("thumb_path"),
         f.get("n_persons", 0), f.get("n_vehicles", 0), f.get("brightness"), f.get("sharpness")))
    return cur.lastrowid


def set_thumb(con, frame_id, path):
    con.execute("UPDATE frames SET thumb_path=? WHERE frame_id=?", (path, frame_id))


def insert_detection(con, frame_id, d):
    con.execute(
        "INSERT INTO detections(frame_id,track_id,class_name,conf,x1,y1,x2,y2,cx,cy,color,region)"
        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
        (frame_id, d["track_id"], d["class_name"], d["conf"], *d["bbox"], d["cx"], d["cy"], d.get("color"), d.get("region")))


def upsert_track(con, t):
    con.execute(
        "INSERT OR REPLACE INTO tracks(track_id,class_name,first_frame,last_frame,first_time,last_time,duration_s,"
        "max_stationary_s,color,status,online_identity) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (t["track_id"], t["class_name"], t["first_frame"], t["last_frame"], t["first_time"], t["last_time"],
         t["duration_s"], t["max_stationary_s"], t.get("color"), t["status"], t.get("online_identity")))


def insert_event(con, sim_time, video_ts, event_type, track_id, class_name, region, message, frame_id):
    con.execute("INSERT INTO events(sim_time,video_ts,event_type,track_id,class_name,region,message,frame_id) VALUES(?,?,?,?,?,?,?,?)",
                (sim_time, video_ts, event_type, track_id, class_name, region, message, frame_id))


def insert_alert(con, sim_time, video_ts, rule_id, severity, track_id, message, evidence_frames,
                 region=None, track_ids=None):
    cur = con.execute(
        "INSERT INTO alerts(sim_time,video_ts,rule_id,severity,track_id,message,evidence_frames,region,track_ids,"
        "last_time,last_video_ts) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (sim_time, video_ts, rule_id, severity, track_id, message, json.dumps(list(evidence_frames)), region,
         json.dumps(list(track_ids if track_ids is not None else ([track_id] if track_id is not None else []))),
         sim_time, video_ts))
    return cur.lastrowid


def update_alert(con, alert_id, message, evidence_frames, track_ids, last_time, last_video_ts, n_updates):
    """Episodic alerts are updated in place instead of creating new rows."""
    con.execute("UPDATE alerts SET message=?, evidence_frames=?, track_ids=?, last_time=?, last_video_ts=?, n_updates=? "
                "WHERE alert_id=?", (message, json.dumps(list(evidence_frames)), json.dumps(list(track_ids)),
                                     last_time, last_video_ts, n_updates, alert_id))


def insert_telemetry(con, t):
    con.execute("INSERT INTO telemetry VALUES(?,?,?,?,?,?)",
                (t["ts"], t["sim_time"], t["battery_pct"], t["status"], t["signal_pct"], t["temp_c"]))


# ---- queries ----
def _rows(cur):
    return [dict(r) for r in cur.fetchall()]


def q_by_class(con, class_name):
    return _rows(con.execute(
        "SELECT f.frame_id,f.sim_time,f.video_ts,d.track_id,d.class_name,d.conf,d.color,d.region "
        "FROM detections d JOIN frames f USING(frame_id) WHERE d.class_name=? ORDER BY f.video_ts", (class_name,)))


def q_by_time(con, t0, t1):
    """t0/t1 are sim_time strings HH:MM:SS (zero-padded, so text comparison works within a day)."""
    return _rows(con.execute(
        "SELECT * FROM frames WHERE sim_time>=? AND sim_time<=? ORDER BY video_ts", (t0, t1)))


def q_by_track(con, track_id):
    return _rows(con.execute(
        "SELECT f.frame_id,f.sim_time,f.video_ts,d.class_name,d.conf,d.cx,d.cy,d.region "
        "FROM detections d JOIN frames f USING(frame_id) WHERE d.track_id=? ORDER BY f.video_ts", (track_id,)))


def q_alerts(con):
    return _rows(con.execute("SELECT * FROM alerts ORDER BY video_ts"))


def q_events(con):
    return _rows(con.execute("SELECT * FROM events ORDER BY video_ts, event_id"))


def insert_alert_update(con, alert_id, action, sim_time, video_ts, track_ids, evidence_frames, message):
    """History of an alert episode: the 'new' row, each 'update' (more evidence) and the 'close'."""
    con.execute("INSERT INTO alert_updates(alert_id,action,sim_time,video_ts,track_ids,evidence_frames,message) "
                "VALUES(?,?,?,?,?,?,?)", (alert_id, action, sim_time, video_ts, json.dumps(list(track_ids or [])),
                                          json.dumps(list(evidence_frames or [])), message))
