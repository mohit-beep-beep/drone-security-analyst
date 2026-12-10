"""Entry point: python -m pipeline.run_pipeline --video data/videos/X.mp4   (outputs -> data/runs/<run_id>/)"""
import argparse, csv, json, os, sys, time
from collections import Counter

import cv2
import numpy as np
import yaml

from db import store
from pipeline import attributes
from pipeline.behaviours import GroupDetector, describe_group_event
from pipeline import stitching
from pipeline.logger import Logger, ThumbStore, describe_state_event
from pipeline.rules import RuleEngine, Snapshot
from pipeline.run_context import RunContext
from pipeline.telemetry_sim import TelemetryCSV, TelemetrySim, validate_telemetry_csv
from pipeline.progress import Progress
from pipeline.tracks import TrackManager
from pipeline.video_source import fmt_clock, frames, parse_clock


def frame_quality(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (320, int(320 * g.shape[0] / g.shape[1])))  # NOTE: downscaled for speed
    return float(g.mean()), float(cv2.Laplacian(g, cv2.CV_64F).var())


class Pipeline:
    """Per-frame logic, independent of YOLO so it can be driven by synthetic detections in tests."""

    def __init__(self, settings, rules, con, zones=None, console=True, frame_size=(1920, 1080), telemetry_rows=None):
        self.s, self.con, self.zones, self.size = settings, con, zones, frame_size
        self.start = parse_clock(settings["sim_start_time"])
        self.tm = TrackManager(settings, rules["B04"]["return_window_s"])
        self.rules = RuleEngine(rules)
        if telemetry_rows is not None:  # uploaded CSV replaces the simulator
            self.tel = TelemetryCSV(telemetry_rows, rules["T01"]["battery_min"], rules["T02"]["signal_min"])
        else:
            self.tel = TelemetrySim(settings["telemetry"], rules["T01"]["battery_min"], rules["T02"]["signal_min"])
        self.thumbs = ThumbStore(con, settings["frames_dir"], settings["thumb_width"],
                                 settings["thumb_cache_frames"], settings["thumb_every_n"], rel_to=settings.get("run_dir"))
        self.log = Logger(con, self.thumbs, console)
        self.groups = GroupDetector(settings["groups"])
        self.last_status, self.last_tel, self.n = "ok", None, 0
        self.last_fid, self.last_ts = None, 0.0

    def step(self, frame_idx, ts, dets, img=None, quality=None, index=True):
        """index=False: tracking-only frame (positions/state updated, nothing indexed, rules not evaluated)."""
        sim = self.start + ts
        if img is not None:
            self.size = (img.shape[1], img.shape[0])
        for d in dets:
            if img is not None and d.color is None:  # persons too: clothing colour feeds tracklet stitching
                d.color = attributes.dominant_colour(img, d.bbox)
            d.region = attributes.region_label(d.cx, d.cy, *self.size, self.zones)
        if not index:
            for etype, t, extra in self.tm.update(ts, frame_idx, None, dets):
                self._track_event(etype, t, extra, sim, ts, self.last_fid)
            return None
        if img is not None:
            quality = quality or frame_quality(img)
        b, sh = quality if quality else (None, None)
        npers = sum(d.class_name == "person" for d in dets)
        fid = store.insert_frame(self.con, dict(frame_idx=frame_idx, video_ts=ts, sim_time=fmt_clock(sim),
                                                n_persons=npers, n_vehicles=len(dets) - npers, brightness=b, sharpness=sh))
        self.thumbs.add(fid, img, self.n)
        self.n += 1
        for d in dets:
            store.insert_detection(self.con, fid, dict(track_id=d.track_id, class_name=d.class_name, conf=d.conf,
                                                       bbox=d.bbox, cx=d.cx, cy=d.cy, color=d.color, region=d.region))
        for etype, t, extra in self.tm.update(ts, frame_idx, fid, dets):
            self._track_event(etype, t, extra, sim, ts, fid)
        for row in self.tel.sample(ts):
            row["sim_time"] = fmt_clock(self.start + row["ts"])
            store.insert_telemetry(self.con, row)
            self.last_tel = row
            if row["status"] != self.last_status:  # log status changes only
                self.log.event("telemetry", None, self.start + row["ts"], ts, fid,
                               f"Drone status: {self.last_status} -> {row['status']} "
                               f"(battery {row['battery_pct']:.0f}%, signal {row['signal_pct']:.0f}%).")
                self.last_status = row["status"]
        for etype, g in self.groups.update(ts, self.tm.active.values()):
            self._group_event(etype, g, sim, ts, fid)
        snap = Snapshot(ts, sim, fid, list(self.tm.active.values()), b, sh, self.last_tel)
        for action, a in self.rules.step(snap):
            self.log.alert(action, a)
        self.last_fid, self.last_ts = fid, ts
        return fid

    def _track_event(self, etype, t, extra, sim, ts, fid):
        # NOTE: events on tracking-only frames are attached to the latest indexed frame
        self.log.event(etype, t, sim, ts, fid, describe_state_event(etype, t, extra))
        if etype == "exit":
            store.upsert_track(self.con, t.row(lambda x: fmt_clock(self.start + x)))

    def _group_event(self, etype, g, sim, ts, fid):
        self.log.event(etype, None, sim, ts, fid, describe_group_event(etype, g, ts), region=g.region, class_name="group")

    def finish(self):
        if self.last_fid is not None:
            for etype, g in self.groups.finish():
                self._group_event(etype, g, self.start + self.last_ts, self.last_ts, self.last_fid)
        for action, a in self.rules.finish():
            self.log.alert(action, a)
        for t in self.tm.active.values():
            store.upsert_track(self.con, t.row(lambda x: fmt_clock(self.start + x)))
        self.con.commit()


def main(argv=None):
    """Runs the pipeline on one video into a fresh data/runs/<run_id>/ folder. Returns the RunContext."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--settings", default="config/settings.yaml")
    ap.add_argument("--rules", default="config/rules.yaml")
    ap.add_argument("--runs-root", help="parent folder for run folders (default: settings runs_root)")
    ap.add_argument("--run-id", help="explicit run id; fails if that run folder already exists")
    ap.add_argument("--reset-db", action="store_true", help="deprecated no-op: every run gets a fresh folder")
    ap.add_argument("--max-seconds", type=float)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--progress-file", help="JSON progress document rewritten while the run proceeds (dashboard jobs)")
    ap.add_argument("--telemetry-csv", help="drone telemetry CSV (ts,battery_pct,signal_pct[,temp_c]); default: simulator")
    a = ap.parse_args(argv)
    s, rules = yaml.safe_load(open(a.settings)), yaml.safe_load(open(a.rules))
    video = a.video or s["video_path"]
    ctx = RunContext(a.runs_root or s["runs_root"], video, s,
                     dict(settings=a.settings, rules=a.rules, tracker=s.get("tracker"), zones="config/zones.yaml"),
                     run_id=a.run_id, argv=sys.argv[1:] if argv is None else list(argv), max_seconds=a.max_seconds)
    s = dict(s, frames_dir=ctx.frames_dir, run_dir=ctx.dir)  # NOTE: all writes go inside the run folder
    prog = Progress(a.progress_file)
    prog.update(force=True, run_id=ctx.run_id, run_dir=ctx.dir, stage="processing", started_at=time.time())
    tel_rows = None
    if a.telemetry_csv:
        tel_rows, errs = validate_telemetry_csv(a.telemetry_csv)
        if errs:
            ctx.finish("failed", error="invalid telemetry CSV: " + "; ".join(errs))
            prog.update(force=True, stage="failed", error="invalid telemetry CSV: " + "; ".join(errs))
            raise ValueError("invalid telemetry CSV: " + "; ".join(errs))
    ctx.meta["telemetry"] = (dict(source="csv", file=os.path.basename(a.telemetry_csv), rows=len(tel_rows))
                             if tel_rows is not None else dict(source="simulated", seed=s["telemetry"].get("seed")))
    ctx.start_console_log()
    try:
        print(f"run_id: {ctx.run_id}  ->  {ctx.dir}")
        if a.reset_db:
            print("note: --reset-db is ignored; every run writes to its own new folder")
        summary = _run(a, s, rules, video, ctx, prog, tel_rows)
    except BaseException as e:
        ctx.stop_console_log()
        ctx.finish("failed", error=repr(e))
        prog.update(force=True, stage="failed", error=repr(e))
        raise
    ctx.stop_console_log()
    ctx.finish("completed", summary)
    prog.update(force=True, stage="pipeline_done", summary=summary)
    return ctx


def _run(a, s, rules, video, ctx, prog=None, tel_rows=None):
    from pipeline.detector import Detector
    prog = prog or Progress(None)
    con = store.connect(ctx.db)
    store.set_meta(con, dict(ctx.meta_rows(), telemetry_source=ctx.meta["telemetry"]["source"]))
    pipe = Pipeline(s, rules, con, attributes.load_zones(), console=not a.quiet, telemetry_rows=tel_rows)
    v = ctx.meta["video"]
    total = None
    if v.get("frames") and v.get("fps"):  # NOTE: same stride arithmetic as video_source.frames
        stride = max(1, round(v["fps"] / s["track_fps"]))
        n_src = v["frames"] if a.max_seconds is None else min(v["frames"], int(a.max_seconds * v["fps"]) + 1)
        total = -(-n_src // stride)
    every = max(1, round(s["track_fps"] / s["index_fps"]))
    tb = yaml.safe_load(open(s["tracker"])).get("track_buffer", 30) if os.path.exists(s["tracker"]) else 30
    if s["lost_after_s"] < tb / s["track_fps"]:
        print(f"WARNING: lost_after_s {s['lost_after_s']}s < track_buffer/track_fps = {tb / s['track_fps']:.1f}s; "
              "revived ByteTrack ids will be logged as new entries")
    det = Detector(s)
    csv_path = ctx.tracks_csv
    fcsv = open(csv_path, "w", newline="")
    w = csv.writer(fcsv)
    w.writerow(["frame_idx", "video_ts", "sim_time", "track_id", "class_name", "conf", "x1", "y1", "x2", "y2"])
    t0, n, nt, ndet = time.time(), 0, 0, 0
    prog.update(force=True, stage="processing", frames_total=total, frames_done=0)
    try:
        for idx, ts, sim, img in frames(video, s["track_fps"], s["sim_start_time"], a.max_seconds):
            dets = det(img)
            for d in dets:  # NOTE: raw tracker output, written before any rule logic, for later MOT evaluation
                w.writerow([idx, f"{ts:.3f}", fmt_clock(sim), d.track_id, d.class_name, f"{d.conf:.3f}",
                            *[f"{v:.1f}" for v in d.bbox]])
            is_index = nt % every == 0
            pipe.step(idx, ts, dets, img, index=is_index)
            nt += 1
            n += is_index
            ndet += len(dets)
            if is_index and n % 50 == 0:
                con.commit()
            el = time.time() - t0
            prog.update(frames_done=nt, frames_indexed=n, video_ts=round(ts, 2), elapsed_s=round(el, 1),
                        fps=round(nt / max(el, 1e-9), 2), detections=ndet, events=pipe.log.n_events,
                        alerts=sum(pipe.log.alert_counts.values()))
    finally:
        fcsv.close()
    prog.update(force=True, stage="indexing", frames_done=nt, frames_indexed=n, detections=ndet)
    pipe.finish()
    st = s.get("stitching", {})
    links, stitched_csv = [], None
    if st.get("enabled"):
        ident, links = stitching.stitch_db(con, st)
        stitched_csv = stitching.stitch_csv(csv_path, ident)
    _export_alerts(con, ctx.alerts_csv)
    run = time.time() - t0
    q = lambda sql: con.execute(sql).fetchone()[0]
    print("\n=== Run summary ===")
    print(f"run_id: {ctx.run_id}  video: {os.path.basename(video)}  "
          f"annotations: {'yes' if ctx.meta['annotations']['available'] else 'no'}")
    print(f"frames tracked: {nt} @ {s['track_fps']} fps  indexed: {n} @ {s['index_fps']} fps  "
          f"({nt / max(run, 1e-9):.1f} tracked fps)  imgsz {s.get('imgsz', 640)}  runtime: {run:.1f}s")
    print(f"tracks: {q('select count(*) from tracks')}  events: {q('select count(*) from events')}  "
          f"alerts: {q('select count(*) from alerts')}")
    for rid, c in sorted(pipe.log.alert_counts.items()):
        print(f"  {rid}: {c}")
    n_person = q("select count(*) from tracks where class_name='person'")
    n_groups = q("select count(*) from events where event_type='group_formed'")
    print(f"person tracks: {n_person}  alert updates merged into open episodes: {pipe.log.n_updates}  groups: {n_groups}")
    n_ident = None
    if st.get("enabled"):
        ids = {}
        for r in con.execute("SELECT track_ids FROM alerts WHERE track_ids IS NOT NULL"):
            for tid in json.loads(r[0]):
                ids[tid] = con.execute("SELECT stitched_id FROM tracks WHERE track_id=?", (tid,)).fetchone()
        n_alert_ids = len({v[0] for v in ids.values() if v})
        for cls, (nt_, ni) in stitching.summary(con).items():
            print(f"stitching: {cls} {nt_} tracks -> {ni} identities ({len(links)} links total)")
        print(f"alerts reference {len(ids)} track ids = {n_alert_ids} stitched identities")
        n_ident = q("select count(distinct stitched_id) from tracks where class_name='person'")
    print(f"outputs: {ctx.dir}")
    summary = dict(frames_tracked=nt, frames_indexed=n, tracks=q("select count(*) from tracks"),
                   person_tracks=n_person, person_identities=n_ident, events=q("select count(*) from events"),
                   alerts=q("select count(*) from alerts"), alerts_by_rule=dict(pipe.log.alert_counts),
                   alert_updates=pipe.log.n_updates, groups=n_groups, stitch_links=len(links),
                   runtime_s=round(run, 1))
    con.close()
    return summary


def _export_alerts(con, path):
    cur = con.execute("SELECT * FROM alerts ORDER BY video_ts")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c[0] for c in cur.description])
        w.writerows(cur.fetchall())


if __name__ == "__main__":
    main()
