"""Run catalogue + read-only access to one run's outputs (the dashboard never writes to a run's database).

A *valid* run folder has run.json with status 'completed', a security.db with the core tables, and >= 1 indexed
frame. Selection never trusts a hard-coded run id: every candidate is verified first.
"""
import bisect
import functools
import json
import os
import re
import sqlite3

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORE_TABLES = {"frames", "detections", "tracks", "events", "alerts", "telemetry"}
VEHICLES = ("car", "truck", "bus", "motorcycle", "bicycle")

RULE_INFO = {  # title + plain-language logic; thresholds are filled from the run's own rules.yaml snapshot
    "B01": ("Loitering", "A person stayed stationary for at least {loiter_s}s."),
    "B02": ("After-hours presence", "A person was visible between {night_start} and {night_end} (simulated clock)."),
    "B03": ("Lingering near a vehicle", "At least one person stayed within {near_px_frac}x their own height of a "
                                        "stationary vehicle for {near_s}s."),
    "B04": ("Vehicle long stop / repeat visit", "A vehicle stayed stationary for {vehicle_stop_s}s, or a vehicle of "
                                                "the same class and colour re-appeared within {return_window_s}s "
                                                "(a candidate only, never an identity claim)."),
    "B05": ("Sudden fast movement", "A person moved faster than {run_speed_frac}x their height per second for "
                                    "{run_s}s."),
    "B06": ("Camera obstruction / tamper", "Frame brightness or sharpness fell by more than {obstruct_drop:.0%} "
                                           "against its rolling median for {obstruct_s}s."),
    "T01": ("Drone low battery", "Battery below {battery_min}%."),
    "T02": ("Drone link degraded", "Signal below {signal_min}%."),
}


def rule_title(rule_id):
    return RULE_INFO.get(rule_id, (rule_id, ""))[0]


def plain_rules(text):
    """Replace internal rule codes (B01, T02, ...) with their plain names for display.
    NOTE: the codes stay in the database, config and evaluation files; users only ever see names."""
    if not text:
        return text
    for rid, (title, _) in RULE_INFO.items():
        t = re.escape(title)
        text = re.sub(rf"\s*\(\s*{rid}\s*\)", "", text)                       # "Loitering (B01)"
        text = re.sub(rf"\b{rid}\b\s*[:·—–-]?\s*(?=\(?{t})", "", text, flags=re.I)  # "B01 Loitering", "B01 (Loitering)"
        text = re.sub(rf"\b{rid}\b", title.lower(), text)                         # bare "B01"
    return text


def load_app_config(path=None):
    path = path or os.environ.get("DSA_APP_CONFIG") or os.path.join(ROOT, "config", "app.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def abspath(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def connect_ro(db_path):
    """Read-only connection: the file is opened mode=ro AND query_only is set, so no statement can write."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(db_path)
    con = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only = ON")
    return con


def verify_run(run_dir):
    """Returns (meta, problems). problems == [] means the run can be shown."""
    problems, meta = [], None
    jp, db = os.path.join(run_dir, "run.json"), os.path.join(run_dir, "security.db")
    try:
        with open(jp) as f:
            meta = json.load(f)
    except (OSError, ValueError) as e:
        return None, [f"run.json unreadable: {e}"]
    if meta.get("status") != "completed":
        problems.append(f"status is {meta.get('status')!r}")
    if not os.path.exists(db):
        problems.append("security.db missing")
        return meta, problems
    try:
        con = connect_ro(db)
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not CORE_TABLES <= tables:
            problems.append(f"db lacks tables {sorted(CORE_TABLES - tables)}")
        elif con.execute("SELECT count(*) FROM frames").fetchone()[0] == 0:
            problems.append("no indexed frames")
        else:
            rm = dict(con.execute("SELECT key, value FROM run_meta").fetchall()) if "run_meta" in tables else {}
            if rm.get("video_name") and rm["video_name"] != meta.get("video", {}).get("name"):
                problems.append("db run_meta video differs from run.json")
        con.close()
    except sqlite3.Error as e:
        problems.append(f"db error: {e}")
    return meta, problems


def scan_runs(roots):
    """All run folders under the given roots, newest first, with verification results."""
    out = []
    for root in roots:
        root = abspath(root)
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            d = os.path.join(root, name)
            if not os.path.isfile(os.path.join(d, "run.json")):
                continue
            meta, problems = verify_run(d)
            out.append(dict(run_id=name, dir=d, meta=meta or {}, problems=problems, valid=not problems,
                            video=(meta or {}).get("video", {}).get("name"),
                            is_upload=bool((meta or {}).get("upload")) or "_upload-" in name,
                            full=(meta or {}).get("max_seconds") is None,
                            finished_at=(meta or {}).get("finished_at") or ""))
    out.sort(key=lambda r: (r["finished_at"], r["run_id"]), reverse=True)
    return out


def select_demo_run(roots, video_name, pinned=None):
    """Latest valid, full-length, non-upload run of exactly this video (or the pinned one, if valid)."""
    runs = [r for r in scan_runs(roots) if r["valid"] and r["video"] == video_name and not r["is_upload"] and r["full"]]
    if pinned:
        for r in runs:
            if r["run_id"] == pinned:
                return r
    return runs[0] if runs else None


class RunData:
    """Everything the dashboard and the AI analyst read about one run. All SQL is parameterised and read-only."""

    def __init__(self, run_dir):
        self.dir = run_dir
        self.run_id = os.path.basename(run_dir.rstrip("/"))
        with open(os.path.join(run_dir, "run.json")) as f:
            self.meta = json.load(f)
        self.con = connect_ro(os.path.join(run_dir, "security.db"))
        self.tables = {r[0] for r in self.con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        rp = os.path.join(run_dir, "config", "rules.yaml")
        self.rules = yaml.safe_load(open(rp)) if os.path.exists(rp) else {}
        v = self.meta.get("video", {})
        self.frame_w, self.frame_h = v.get("width") or 1920, v.get("height") or 1080

    # ---------- helpers ----------
    def q(self, sql, args=()):
        return [dict(r) for r in self.con.execute(sql, args).fetchall()]

    def one(self, sql, args=()):
        r = self.con.execute(sql, args).fetchone()
        return r[0] if r else None

    def thumb_abspath(self, rel):
        if not rel:
            return None
        p = rel if os.path.isabs(rel) else os.path.join(self.dir, rel)
        return p if os.path.exists(p) else None

    @property
    def has_annotations(self):
        return bool(self.meta.get("annotations", {}).get("available"))

    @property
    def duration_s(self):
        d = self.meta.get("video", {}).get("duration_s")
        if self.meta.get("max_seconds"):
            d = min(d or 1e9, self.meta["max_seconds"])
        return float(d or self.one("SELECT max(video_ts) FROM frames") or 0.0)

    def telemetry_source(self):
        t = self.meta.get("telemetry")
        if t:
            return t
        return dict(source="simulated", seed=self.meta.get("settings", {}).get("telemetry", {}).get("seed"))

    @functools.lru_cache(maxsize=None)
    def cols(self, table):
        """Columns a table has in THIS run's db. NOTE: runs made by older pipeline versions lack newer columns."""
        return {r[1] for r in self.con.execute(f"PRAGMA table_info({table})")} if table in self.tables else set()

    def identity_of(self):
        """track_id -> displayed identity (post-hoc stitched id, else the online identity, else itself)."""
        have = self.cols("tracks")
        pick = ", ".join(c if c in have else f"NULL AS {c}" for c in ("stitched_id", "online_identity"))
        return {r["track_id"]: (r["stitched_id"] or r["online_identity"] or r["track_id"])
                for r in self.q(f"SELECT track_id, {pick} FROM tracks")}

    # ---------- overview ----------
    def overview(self):
        s = self.meta.get("summary") or {}
        sid = "stitched_id" if "stitched_id" in self.cols("tracks") else "NULL"
        cls = self.q(f"SELECT class_name, count(*) n, count(DISTINCT coalesce({sid}, track_id)) ids "
                     "FROM tracks GROUP BY class_name")
        by = {r["class_name"]: r for r in cls}
        persons = by.get("person", {})
        veh_tracks = sum(by[c]["n"] for c in by if c in VEHICLES)
        veh_ids = sum(by[c]["ids"] for c in by if c in VEHICLES)
        tel = self.q("SELECT min(battery_pct) bmin, max(battery_pct) bmax, min(signal_pct) smin FROM telemetry")[0]
        last = self.q("SELECT status, battery_pct, signal_pct, sim_time FROM telemetry ORDER BY ts DESC LIMIT 1")
        v = self.meta.get("video", {})
        return dict(
            run_id=self.run_id, video=v.get("name"), duration_s=round(self.duration_s, 1),
            resolution=f"{v.get('width')}x{v.get('height')}" if v.get("width") else None, source_fps=v.get("fps"),
            sim_start=self.meta.get("settings", {}).get("sim_start_time"),
            person_tracks=persons.get("n", 0), person_identities=persons.get("ids", 0),
            vehicle_tracks=veh_tracks, vehicle_identities=veh_ids,
            classes={c: dict(tracks=r["n"], identities=r["ids"]) for c, r in by.items()},
            tracks=self.one("SELECT count(*) FROM tracks"), events=self.one("SELECT count(*) FROM events"),
            alerts=self.one("SELECT count(*) FROM alerts"),
            frames_indexed=self.one("SELECT count(*) FROM frames"),
            thumbnails=self.one("SELECT count(*) FROM frames WHERE thumb_path IS NOT NULL"),
            index_fps=self.meta.get("model", {}).get("index_fps"), track_fps=self.meta.get("model", {}).get("track_fps"),
            detections=self.one("SELECT count(*) FROM detections"),
            telemetry_source=self.telemetry_source(), telemetry_last=last[0] if last else None,
            battery_min=tel["bmin"], signal_min=tel["smin"],
            runtime_s=s.get("runtime_s"), frames_tracked=s.get("frames_tracked"),
            has_annotations=self.has_annotations, started_at=self.meta.get("started_at"))

    # ---------- logs ----------
    def events(self, classes=None, event_types=None, t0=None, t1=None, track=None, limit=None):
        sql, args = "SELECT * FROM events WHERE 1=1", []
        if classes:
            sql += f" AND class_name IN ({','.join('?' * len(classes))})"
            args += list(classes)
        if event_types:
            sql += f" AND event_type IN ({','.join('?' * len(event_types))})"
            args += list(event_types)
        if t0 is not None:
            sql += " AND video_ts >= ?"
            args.append(float(t0))
        if t1 is not None:
            sql += " AND video_ts <= ?"
            args.append(float(t1))
        if track is not None:
            ids = self.tracks_of_identity(int(track))
            sql += f" AND track_id IN ({','.join('?' * len(ids))})"
            args += ids
        sql += " ORDER BY video_ts, event_id"
        if limit:
            sql += " LIMIT ?"
            args.append(int(limit))
        rows = self.q(sql, args)
        ident = self.identity_of()
        thumbs = dict(self.con.execute("SELECT frame_id, thumb_path FROM frames WHERE thumb_path IS NOT NULL"))
        alert_by_frame = self._alerts_by_frame()
        for r in rows:
            r["identity"] = ident.get(r["track_id"]) if r["track_id"] is not None else None
            r["thumb_path"] = thumbs.get(r["frame_id"])
            r["alert_ids"] = alert_by_frame.get(r["frame_id"], [])
        return rows

    def tracks_of_identity(self, tid):
        """A track id or identity number -> every raw track id sharing that identity (or just itself)."""
        ident = self.identity_of()
        root = ident.get(tid, tid)
        ids = sorted({t for t, i in ident.items() if i == root} | {tid})
        return ids

    def event_types(self):
        return [r[0] for r in self.con.execute("SELECT DISTINCT event_type FROM events ORDER BY 1")]

    def classes(self):
        return [r[0] for r in self.con.execute("SELECT DISTINCT class_name FROM detections ORDER BY 1")]

    # ---------- alerts ----------
    def alerts(self, rule_id=None):
        rows = self.q("SELECT * FROM alerts" + (" WHERE rule_id=?" if rule_id else "") + " ORDER BY video_ts",
                      (rule_id,) if rule_id else ())
        ident = self.identity_of()
        upd = self.alert_updates()
        for a in rows:
            a["evidence"] = json.loads(a["evidence_frames"] or "[]")
            a["track_list"] = json.loads(a.get("track_ids") or "[]") or ([a["track_id"]] if a["track_id"] else [])
            a["identities"] = sorted({ident.get(t, t) for t in a["track_list"]})
            a["title"] = RULE_INFO.get(a["rule_id"], (a["rule_id"], ""))[0]
            a["explanation"] = self.rule_explanation(a["rule_id"])
            a["history"] = [u for u in upd if u["alert_id"] == a["alert_id"]]
            # NOTE: the rule engine also emits 'close' for episodes still open when the footage ends; those are
            # reported as active-at-end, not as resolved
            end = self.duration_s - 0.5
            closed = [u for u in a["history"] if u["action"] == "close" and u["video_ts"] < end]
            a["state"] = "closed" if closed else "open"
            a["closed_ts"] = closed[-1]["video_ts"] if closed else None
        return rows

    def alert(self, alert_id):
        for a in self.alerts():
            if a["alert_id"] == int(alert_id):
                return a
        return None

    def alert_updates(self):
        if "alert_updates" not in self.tables:  # runs made before the history table existed
            return []
        rows = self.q("SELECT * FROM alert_updates ORDER BY video_ts, update_id")
        for u in rows:
            u["track_list"] = json.loads(u["track_ids"] or "[]")
            u["evidence"] = json.loads(u["evidence_frames"] or "[]")
        return rows

    def _alerts_by_frame(self):
        out = {}
        for a in self.q("SELECT alert_id, evidence_frames FROM alerts"):
            for f in json.loads(a["evidence_frames"] or "[]"):
                out.setdefault(f, []).append(a["alert_id"])
        return out

    def rule_explanation(self, rule_id):
        title, tmpl = RULE_INFO.get(rule_id, (rule_id, ""))
        try:
            return tmpl.format(**self.rules.get(rule_id, {}))
        except (KeyError, ValueError, IndexError):
            return tmpl

    def feed(self):
        """Chronological feed: log events + alert lifecycle (new / update / close), each with its video_ts."""
        items = [dict(kind="event", **e) for e in self.events()]
        alerts = {a["alert_id"]: a for a in self.alerts()}
        hist = self.alert_updates()
        if hist:
            for u in hist:
                a = alerts.get(u["alert_id"])
                if a:
                    kind = "alert_" + u["action"]
                    if kind == "alert_close" and a["state"] == "open":
                        kind = "alert_end"
                    items.append(dict(kind=kind, video_ts=u["video_ts"], sim_time=u["sim_time"],
                                      alert_id=u["alert_id"], rule_id=a["rule_id"], severity=a["severity"],
                                      title=a["title"], message=u["message"], region=a["region"],
                                      evidence=u["evidence"], track_list=u["track_list"]))
        else:  # older runs: only the alert's first appearance is known
            for a in alerts.values():
                items.append(dict(kind="alert_new", video_ts=a["video_ts"], sim_time=a["sim_time"],
                                  alert_id=a["alert_id"], rule_id=a["rule_id"], severity=a["severity"],
                                  title=a["title"], message=a["message"], region=a["region"],
                                  evidence=a["evidence"], track_list=a["track_list"]))
        order = {"alert_new": 0, "event": 1, "alert_update": 2, "alert_close": 3, "alert_end": 4}
        items.sort(key=lambda i: (i["video_ts"], order[i["kind"]]))
        return items

    # ---------- frame index ----------
    @functools.cached_property
    def thumb_index(self):
        rows = self.q("SELECT frame_id, video_ts, thumb_path FROM frames WHERE thumb_path IS NOT NULL ORDER BY video_ts")
        return [r["video_ts"] for r in rows], rows

    def frame_at(self, t):
        """Latest stored thumbnail at or before video time t (what the replay player shows)."""
        ts, rows = self.thumb_index
        i = bisect.bisect_right(ts, t) - 1
        return rows[i] if i >= 0 else (rows[0] if rows else None)

    def frame(self, frame_id):
        r = self.q("SELECT * FROM frames WHERE frame_id=?", (int(frame_id),))
        if not r:
            return None
        f = r[0]
        ident = self.identity_of()
        f["detections"] = self.q("SELECT track_id, class_name, conf, x1, y1, x2, y2, color, region FROM detections "
                                 "WHERE frame_id=? ORDER BY class_name, track_id", (f["frame_id"],))
        for d in f["detections"]:
            d["identity"] = ident.get(d["track_id"])
        f["events"] = self.q("SELECT event_id, event_type, message, track_id FROM events WHERE frame_id=?",
                             (f["frame_id"],))
        f["alert_ids"] = self._alerts_by_frame().get(f["frame_id"], [])
        return f

    def search_frames(self, classes=None, t0=None, t1=None, track=None, event_type=None, rule_id=None,
                      region=None, near_vehicle=False, images_only=False, limit=None):
        """Frame-index search. Every filter is optional; all are AND-ed."""
        sql, args = ("SELECT DISTINCT f.frame_id, f.frame_idx, f.video_ts, f.sim_time, f.thumb_path, f.n_persons, "
                     "f.n_vehicles FROM frames f LEFT JOIN detections d ON d.frame_id = f.frame_id WHERE 1=1"), []
        if classes:
            sql += f" AND d.class_name IN ({','.join('?' * len(classes))})"
            args += list(classes)
        if region:
            sql += " AND d.region = ?"
            args.append(region)
        if track is not None:
            ids = self.tracks_of_identity(int(track))
            sql += f" AND d.track_id IN ({','.join('?' * len(ids))})"
            args += ids
        if t0 is not None:
            sql += " AND f.video_ts >= ?"
            args.append(float(t0))
        if t1 is not None:
            sql += " AND f.video_ts <= ?"
            args.append(float(t1))
        if event_type:
            sql += " AND f.frame_id IN (SELECT frame_id FROM events WHERE event_type = ?)"
            args.append(event_type)
        if rule_id:
            sql += (" AND f.frame_id IN (SELECT CAST(j.value AS INTEGER) FROM alerts a, json_each(a.evidence_frames) j "
                    "WHERE a.rule_id = ?)")
            args.append(rule_id)
        if images_only:
            sql += " AND f.thumb_path IS NOT NULL"
        sql += " ORDER BY f.video_ts"
        rows = self.q(sql, args)
        if near_vehicle:
            keep = self._near_vehicle_frames()
            rows = [r for r in rows if r["frame_id"] in keep]
        if limit:
            rows = rows[: int(limit)]
        if rows:
            ids = [r["frame_id"] for r in rows]
            cls = {}
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                for d in self.q(f"SELECT frame_id, class_name, track_id FROM detections WHERE frame_id IN "
                                f"({','.join('?' * len(chunk))})", chunk):
                    cls.setdefault(d["frame_id"], []).append((d["class_name"], d["track_id"]))
            by_frame = self._alerts_by_frame()
            for r in rows:
                dets = cls.get(r["frame_id"], [])
                r["classes"] = sorted({c for c, _ in dets})
                r["track_ids"] = sorted({t for _, t in dets if t is not None})
                r["alert_ids"] = by_frame.get(r["frame_id"], [])
        return rows

    @functools.cached_property
    def _near_frames(self):
        """Frames where a person centre lies within B03's near_px_frac x person height of a vehicle box.
        NOTE: same geometry as rule B03 but without its 'vehicle is stationary' and duration conditions."""
        frac = self.rules.get("B03", {}).get("near_px_frac", 1.0)
        dets = self.q("SELECT frame_id, class_name, x1, y1, x2, y2 FROM detections ORDER BY frame_id")
        by = {}
        for d in dets:
            by.setdefault(d["frame_id"], []).append(d)
        keep = set()
        for fid, ds in by.items():
            ps = [d for d in ds if d["class_name"] == "person"]
            vs = [d for d in ds if d["class_name"] in VEHICLES]
            for p in ps:
                px, py, ph = (p["x1"] + p["x2"]) / 2, (p["y1"] + p["y2"]) / 2, max(1.0, p["y2"] - p["y1"])
                if any(((max(v["x1"] - px, 0, px - v["x2"]) ** 2 + max(v["y1"] - py, 0, py - v["y2"]) ** 2) ** 0.5)
                       <= frac * ph for v in vs):
                    keep.add(fid)
                    break
        return keep

    def _near_vehicle_frames(self):
        return self._near_frames

    def regions(self):
        return [r[0] for r in self.con.execute("SELECT DISTINCT region FROM detections WHERE region IS NOT NULL "
                                               "ORDER BY 1")]

    # ---------- tracks / telemetry ----------
    def track(self, tid):
        ids = self.tracks_of_identity(int(tid))
        rows = self.q(f"SELECT * FROM tracks WHERE track_id IN ({','.join('?' * len(ids))}) ORDER BY first_frame", ids)
        return dict(query=int(tid), identity=self.identity_of().get(int(tid), int(tid)), tracks=rows,
                    events=self.events(track=int(tid)))

    def telemetry(self):
        return self.q("SELECT * FROM telemetry ORDER BY ts")

    # ---------- evaluation ----------
    def latest_eval(self):
        d = os.path.join(self.dir, "eval")
        if not os.path.isdir(d):
            return None
        for name in sorted(os.listdir(d), reverse=True):
            mp = os.path.join(d, name, "metrics.json")
            if os.path.exists(mp):
                with open(mp) as f:
                    m = json.load(f)
                rp = os.path.join(d, name, "report.md")
                m["_dir"] = os.path.join(d, name)
                m["_report"] = open(rp).read() if os.path.exists(rp) else None
                return m
        return None

    def performance(self):
        s = self.meta.get("summary") or {}
        rt, dur = s.get("runtime_s"), self.duration_s
        return dict(runtime_s=rt, video_s=round(dur, 1), frames_tracked=s.get("frames_tracked"),
                    processing_fps=round(s["frames_tracked"] / rt, 2) if rt and s.get("frames_tracked") else None,
                    runtime_per_video_min=round(rt / (dur / 60), 1) if rt and dur else None,
                    realtime_factor=round(dur / rt, 2) if rt and dur else None,
                    track_fps=self.meta.get("model", {}).get("track_fps"),
                    imgsz=self.meta.get("model", {}).get("imgsz"), platform=self.meta.get("platform"))

    def close(self):
        self.con.close()
