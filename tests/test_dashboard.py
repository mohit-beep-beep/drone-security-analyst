"""Phase 3: dashboard service layer, upload validation, background jobs, replay clock, AI analyst.

Every test builds its own runs in tmp_path (synthetic detections, no YOLO) and never touches data/runs.
Only test_upload_jobs_are_isolated runs the real pipeline (YOLO on a 2-second synthetic clip) in a subprocess.
"""
import json
import os
import re
import sqlite3
import subprocess
import sys
import time

import cv2
import numpy as np
import pytest
import yaml

from db import store
from dashboard.replay import ReplayClock, visible
from pipeline.detector import Detection
from pipeline.progress import Progress, read as read_progress
from pipeline.run_context import RunContext
from pipeline.run_pipeline import Pipeline
from service import uploads
from service.analyst import Analyst, Tools
from service.jobs import JobManager
from service.runs import RunData, connect_ro, scan_runs, select_demo_run

W, H = 480, 270  # synthetic frame size


def make_run(root, video="demo.mp4", start="23:59:00", seconds=80, persons=True, car=True, max_seconds=None,
             status="completed", run_id=None):
    """A complete run folder produced by the real Pipeline from synthetic detections + synthetic images."""
    s, rules = yaml.safe_load(open("config/settings.yaml")), yaml.safe_load(open("config/rules.yaml"))
    ctx = RunContext(str(root), f"x/{video}", s, dict(settings="config/settings.yaml", rules="config/rules.yaml"),
                     run_id=run_id, max_seconds=max_seconds)
    s = dict(s, frames_dir=ctx.frames_dir, run_dir=ctx.dir, sim_start_time=start,
             telemetry=dict(s["telemetry"], dip_prob=0.0))
    con = store.connect(ctx.db)
    store.set_meta(con, ctx.meta_rows())
    pipe = Pipeline(s, rules, con, console=False, frame_size=(W, H))
    img = np.full((H, W, 3), 90, np.uint8)
    n = 0
    for i in range(int(seconds * 5)):
        ts = i / 5
        dets = []
        if persons:
            dets.append(Detection(7, "person", 0.9, (200, 100, 220, 150)))   # stands still next to the car
        if car and ts >= 2:
            dets.append(Detection(3, "car", 0.9, (230, 110, 300, 150), color="white"))
        pipe.step(i * 6, ts, dets, img.copy(), quality=(120.0, 300.0))
        n += 1
    pipe.finish()
    con.commit()
    con.close()
    ctx.meta["video"].update(width=W, height=H, duration_s=seconds, fps=30.0)
    ctx.finish(status, dict(frames_tracked=n, frames_indexed=n, runtime_s=2.0, alerts=0))
    return ctx


@pytest.fixture
def run(tmp_path):
    return make_run(tmp_path / "runs")


@pytest.fixture
def rd(run):
    r = RunData(run.dir)
    yield r
    r.close()


# ------------------------------------------------------------------ 2. demo run selection
def test_demo_selects_latest_valid_completed_run(tmp_path):
    root = tmp_path / "runs"
    old = make_run(root, seconds=10, run_id="20200101-000000_demo")
    new = make_run(root, seconds=10, run_id="20200102-000000_demo")
    make_run(root, seconds=10, run_id="20200103-000000_demo", max_seconds=5)          # partial run: skipped
    make_run(root, seconds=10, run_id="20200104-000000_upload-abc_demo")             # upload: skipped
    make_run(root, seconds=10, run_id="20200105-000000_other", video="other.mp4")    # other video
    bad = make_run(root, seconds=10, run_id="20200106-000000_demo")
    os.remove(os.path.join(bad.dir, "security.db"))                                  # broken: skipped
    failed = make_run(root, seconds=10, run_id="20200107-000000_demo", status="failed")
    # finished_at decides "latest": make the valid ones clearly ordered
    for ctx, t in ((old, "2020-01-01T00:00:00"), (new, "2020-01-02T00:00:00")):
        m = json.load(open(ctx.json_path))
        m["finished_at"] = t
        json.dump(m, open(ctx.json_path, "w"))
    pick = select_demo_run([str(root)], "demo.mp4")
    assert pick["run_id"] == "20200102-000000_demo"
    assert select_demo_run([str(root)], "demo.mp4", pinned="20200101-000000_demo")["run_id"] == "20200101-000000_demo"
    assert select_demo_run([str(root)], "demo.mp4", pinned=os.path.basename(failed.dir))["run_id"] == pick["run_id"]
    assert select_demo_run([str(root)], "missing.mp4") is None
    flagged = {r["run_id"]: r for r in scan_runs([str(root)])}
    assert not flagged["20200106-000000_demo"]["valid"] and not flagged["20200107-000000_demo"]["valid"]


# ------------------------------------------------------------------ 1 + 3. app loads; demo never runs YOLO
def _app_cfg(tmp_path, root):
    cfg = yaml.safe_load(open("config/app.yaml"))
    cfg["runs_roots"] = [str(root)]
    cfg["demo"].update(primary_video="demo.mp4", extra_videos=[], pinned_run_id=None, labels={"demo.mp4": "Footage 1"})
    cfg["upload"]["uploads_dir"] = str(tmp_path / "uploads")
    p = tmp_path / "app.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def test_app_loads_demo_without_inference(tmp_path, monkeypatch, run):
    from streamlit.testing.v1 import AppTest
    import pipeline.detector as det

    def boom(*a, **k):
        raise AssertionError("the demo must not construct the YOLO detector")
    monkeypatch.setattr(det.Detector, "__init__", boom)
    monkeypatch.setenv("DSA_APP_CONFIG", _app_cfg(tmp_path, tmp_path / "runs"))
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    import streamlit as st
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(os.path.abspath("streamlit_app.py"), default_timeout=60).run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "DEMO REPLAY — PRECOMPUTED ANALYSIS" in text and "Footage 1" in text
    assert "demo.mp4" not in text  # the display name replaces the file name
    assert not os.path.exists(tmp_path / "uploads" / ".active.lock")
    # upload mode renders too (same app, other source)
    at.session_state["_mode_next"] = "Analyse your own video"
    at.run()
    assert not at.exception, at.exception
    st.cache_resource.clear()
    st.cache_data.clear()


# ------------------------------------------------------------------ 4. replay follows video timestamps
def test_replay_clock_and_feed_follow_video_time():
    c = ReplayClock(100.0, {})
    assert c.now(wall=50) == 0.0
    c.play(wall=10)
    assert c.now(wall=15) == pytest.approx(5.0)
    c.set_speed(4, wall=15)
    assert c.now(wall=17) == pytest.approx(13.0)
    c.pause(wall=17)
    assert c.now(wall=99) == pytest.approx(13.0)
    c.seek(90, wall=99)
    c.play(wall=100)
    assert c.now(wall=200) == 100.0 and not c.playing  # stops at the end
    c.play(wall=300)  # starting at the end restarts
    assert c.now(wall=300) == 0.0
    items = [dict(video_ts=t) for t in (0.0, 1.0, 2.5, 7.0)]
    assert len(visible(items, 2.5)) == 3 and len(visible(items, 0.5)) == 1 and visible(items, -1) == []


def test_feed_is_chronological_and_progressive(rd):
    feed = rd.feed()
    ts = [i["video_ts"] for i in feed]
    assert ts == sorted(ts) and feed
    kinds = {i["kind"] for i in feed}
    assert "event" in kinds and "alert_new" in kinds
    for t in (5.0, 30.0, 70.0):
        assert all(i["video_ts"] <= t for i in visible(feed, t))
    assert len(visible(feed, 70.0)) > len(visible(feed, 5.0))


# ------------------------------------------------------------------ 12. logs chronological
def test_logs_chronological_and_filtered(rd):
    ev = rd.events()
    assert [e["video_ts"] for e in ev] == sorted(e["video_ts"] for e in ev)
    cars = rd.events(classes=["car"])
    assert cars and all(e["class_name"] == "car" for e in cars)
    win = rd.events(t0=1.0, t1=10.0)
    assert all(1.0 <= e["video_ts"] <= 10.0 for e in win)
    assert all(e["track_id"] == 7 for e in rd.events(track=7))


# ------------------------------------------------------------------ 13. alerts -> evidence
def test_alerts_link_to_existing_evidence(rd):
    al = rd.alerts()
    assert {"B01", "B02", "B03"} <= {a["rule_id"] for a in al}
    for a in al:
        assert a["evidence"] and a["explanation"]
        for fid in a["evidence"]:
            f = rd.frame(fid)
            assert f is not None and a["alert_id"] in f["alert_ids"]
            assert rd.thumb_abspath(f["thumb_path"])  # evidence image exists on disk
        assert a["history"] and a["history"][0]["action"] == "new"  # episode timeline starts with the alert


# ------------------------------------------------------------------ 14. frame queries
def test_frame_queries(rd):
    n = rd.one("SELECT count(*) FROM frames")
    assert len(rd.search_frames()) == n
    car = rd.search_frames(classes=["car"])
    assert car and all("car" in r["classes"] for r in car) and len(car) < n
    win = rd.search_frames(t0=10, t1=20)
    assert win and all(10 <= r["video_ts"] <= 20 for r in win)
    assert all(7 in r["track_ids"] for r in rd.search_frames(track=7))
    b01 = rd.search_frames(rule_id="B01")
    ev = {f for a in rd.alerts("B01") for f in a["evidence"]}
    assert {r["frame_id"] for r in b01} == ev
    near = rd.search_frames(near_vehicle=True)
    assert near and {r["frame_id"] for r in near} <= {r["frame_id"] for r in car}
    imgs = rd.search_frames(images_only=True)
    assert imgs and all(r["thumb_path"] for r in imgs) and len(imgs) < n
    ent = rd.search_frames(event_type="enter")
    assert {r["frame_id"] for r in ent} == {e["frame_id"] for e in rd.events(event_types=["enter"])}
    assert rd.frame_at(0.0)["video_ts"] <= 0.6 and rd.frame_at(1e9)["video_ts"] == max(r["video_ts"] for r in imgs)


# ------------------------------------------------------------------ 15. read-only access for the AI
def test_ai_access_is_read_only(rd, run, monkeypatch):
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(sqlite3.OperationalError):
        rd.con.execute("DELETE FROM alerts")
    with pytest.raises(sqlite3.OperationalError):
        connect_ro(run.db).execute("CREATE TABLE x(a)")
    before = (os.path.getmtime(run.db), os.path.getsize(run.db))
    an = Analyst(rd, yaml.safe_load(open("config/app.yaml")))
    for q in ["What happened in this video?", "How many vehicles appeared?", "When did the car enter?",
              "Were any people loitering?", "Which alerts were generated?", "Show evidence for alert 1",
              "What happened near the parked vehicle?", "track 7", "'; DROP TABLE alerts; --"]:
        r = an.ask(q)
        assert r["text"]
        assert all(c["tool"] in Tools.NAMES for c in r["tool_calls"])
    assert (os.path.getmtime(run.db), os.path.getsize(run.db)) == before
    assert rd.one("SELECT count(*) FROM alerts") > 0
    assert set(Tools.NAMES) == {n for n in dir(Tools) if not n.startswith("_") and n not in ("NAMES", "as_functions", "declarations", "run")}


# ------------------------------------------------------------------ 16 + 17. summary per run; no API key
def test_summary_uses_selected_run_and_works_without_key(tmp_path, monkeypatch):
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    cfg = yaml.safe_load(open("config/app.yaml"))
    a = RunData(make_run(tmp_path / "r", seconds=80).dir)
    b = RunData(make_run(tmp_path / "r", seconds=20, persons=False, start="12:00:00").dir)
    sa, sb = Analyst(a, cfg).summary(), Analyst(b, cfg).summary()
    assert sa["provider"] == sb["provider"] == "deterministic"
    assert "loitering" in sa["text"] and "loitering" not in sb["text"] and "no alerts" in sb["text"]
    assert not re.search(r"\b[BT]0\d\b", sa["text"])  # internal rule codes are never shown to users
    assert os.path.exists(os.path.join(a.dir, "ai", "summary.json"))
    assert json.load(open(os.path.join(b.dir, "ai", "summary.json")))["text"] == sb["text"]  # cached per run
    assert Analyst(a, cfg).summary()["generated_at"] == sa["generated_at"]  # served from cache


def test_llm_failure_falls_back(rd, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-real-key")
    an = Analyst(rd, yaml.safe_load(open("config/app.yaml")))

    def down():
        raise ConnectionError("provider unreachable")
    monkeypatch.setattr(an, "_client", down)
    s = an.summary(refresh=True)
    assert s["provider"] == "deterministic" and "llm_error" in s and s["text"]
    r = an.ask("Which alerts were generated?")
    assert "offline analyst" in r["text"] and "Loitering" in r["text"]
    assert not re.search(r"\b[BT]0\d\b", r["text"].split("offline analyst.)")[-1])


# ------------------------------------------------------------------ 5-7. upload validation
def _clip(path, seconds=2, fps=10, size=(160, 120)):
    for cc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*cc), fps, size)
        if w.isOpened():
            break
    for i in range(int(seconds * fps)):
        f = np.full((size[1], size[0], 3), 60, np.uint8)
        cv2.rectangle(f, (10 + i, 30), (40 + i, 90), (200, 200, 200), -1)
        w.write(f)
    w.release()
    return str(path)


LIM = dict(max_mb=25, max_seconds=60, max_width=1920, max_height=1080,
           allowed_codecs=["h264", "avc1", "hevc", "hvc1", "hev1", "mp4v", "fmp4", "mpeg4"])


def test_upload_validation(tmp_path):
    ok = _clip(tmp_path / "ok.mp4")
    info, err = uploads.validate_video(ok, LIM)
    assert err == [] and info["duration_s"] == pytest.approx(2.0, abs=0.2)
    _, err = uploads.validate_video(ok, dict(LIM, max_mb=0.001))                       # oversized
    assert err and "limit" in err[0]
    _, err = uploads.validate_video(_clip(tmp_path / "long.mp4", seconds=4), dict(LIM, max_seconds=3))  # too long
    assert err and "long" in " ".join(err)
    _, err = uploads.validate_video(ok, dict(LIM, max_width=100, max_height=100))      # resolution
    assert err and "resolution" in " ".join(err)
    (tmp_path / "fake.mp4").write_bytes(b"this is not a video at all")                 # wrong content, .mp4 name
    _, err = uploads.validate_video(str(tmp_path / "fake.mp4"), LIM)
    assert err and "MP4" in err[0]
    data = open(ok, "rb").read()
    (tmp_path / "trunc.mp4").write_bytes(data[: len(data) // 3])                        # corrupted
    _, err = uploads.validate_video(str(tmp_path / "trunc.mp4"), LIM)
    assert err
    (tmp_path / "empty.mp4").write_bytes(b"")
    assert uploads.validate_video(str(tmp_path / "empty.mp4"), LIM)[1]


def test_telemetry_csv_validation(tmp_path):
    from pipeline.telemetry_sim import TelemetryCSV, validate_telemetry_csv
    good = tmp_path / "t.csv"
    good.write_text("ts,battery_pct,signal_pct,temp_c\n0,100,90,30\n1,15,90,30\n2,50,20,\n")
    rows, err = validate_telemetry_csv(str(good))
    assert err == [] and len(rows) == 3
    out = TelemetryCSV(rows, 20, 40).sample(2.0)
    assert [r["status"] for r in out] == ["ok", "low_battery", "link_degraded"]
    for body, msg in [("ts,battery\n0,1\n", "missing"), ("ts,battery_pct,signal_pct,status\n0,1,2,ok\n", "unsupported"),
                      ("ts,battery_pct,signal_pct\n1,50,50\n1,50,50\n", "increasing"),
                      ("ts,battery_pct,signal_pct\n0,150,50\n", "0-100"), ("ts,battery_pct,signal_pct\nx,1,2\n", "numeric"),
                      ("ts,battery_pct,signal_pct\n", "no data")]:
        p = tmp_path / "bad.csv"
        p.write_text(body)
        rows, err = validate_telemetry_csv(str(p))
        assert rows == [] and msg in " ".join(err), (body, err)


# ------------------------------------------------------------------ 8-11. jobs: isolation + progress
def _jm(tmp_path, **up):
    cfg = yaml.safe_load(open("config/app.yaml"))
    cfg["upload"].update(uploads_dir=str(tmp_path / "uploads"), **up)
    return JobManager(cfg, runs_root=str(tmp_path / "runs"))


def _wait(jm, job, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        jm.pump()
        s = jm.status(job)
        if s["stage"] in ("completed", "failed", "rejected"):
            return s
        time.sleep(0.5)
    raise TimeoutError(jm.status(job))


def test_upload_jobs_are_isolated(tmp_path):
    jm = _jm(tmp_path)
    clip = open(_clip(tmp_path / "c.mp4"), "rb").read()
    tel = b"ts,battery_pct,signal_pct\n0,100,90\n1,10,90\n"
    j1, s1 = jm.create(clip, "same name.mp4", tel, "t.csv")
    j2, s2 = jm.create(clip, "same name.mp4")
    assert j1 != j2 and s1["run_id"] != s2["run_id"]
    assert s1["stage"] == "processing" and s2["stage"] == "queued"  # one active job at a time
    a = _wait(jm, j1)
    assert a["stage"] == "completed", a
    snap = {(d, f, os.path.getsize(os.path.join(d, f))) for d, _, fs in os.walk(a["run_dir"]) for f in fs
            if f != "summary.json"}
    b = _wait(jm, j2)
    assert b["stage"] == "completed", b
    assert a["run_dir"] != b["run_dir"] and os.path.basename(a["run_dir"]) == a["run_id"]
    after = {(d, f, os.path.getsize(os.path.join(d, f))) for d, _, fs in os.walk(a["run_dir"]) for f in fs
             if f != "summary.json"}
    assert snap == after  # the second job did not touch the first run's folder
    for s in (a, b):
        assert os.path.exists(os.path.join(s["run_dir"], "security.db"))
        assert os.path.exists(os.path.join(s["run_dir"], "ai", "summary.json"))
        assert s["frames_done"] == s["frames_total"] > 0 and s["fps"] > 0
    ra, rb = RunData(a["run_dir"]), RunData(b["run_dir"])
    assert ra.telemetry_source()["source"] == "csv" and rb.telemetry_source()["source"] == "simulated"
    assert any(x["rule_id"] == "T01" for x in ra.alerts())  # uploaded telemetry drove the T01 rule
    assert not os.path.exists(os.path.join(jm.dir, ".active.lock"))


def test_rejected_upload_never_starts(tmp_path):
    jm = _jm(tmp_path)
    j, s = jm.create(b"not a video", "x.mp4")
    assert s["stage"] == "rejected" and s["errors"]
    assert not os.path.exists(os.path.join(jm.job_dir(j), "input.mp4"))
    assert not os.path.exists(tmp_path / "runs")  # no run folder was created
    j, s = jm.create(open(_clip(tmp_path / "c.mp4"), "rb").read(), "c.mp4", b"ts,foo\n0,1\n")
    assert s["stage"] == "rejected" and any("telemetry" in e for e in s["errors"])


def test_progress_file_and_dead_worker(tmp_path):
    p = Progress(str(tmp_path / "p.json"), min_interval_s=10)
    p.update(force=True, stage="processing", frames_done=0)
    p.update(frames_done=5)                       # throttled: not written yet
    assert read_progress(str(tmp_path / "p.json"))["frames_done"] == 0
    p.update(force=True, frames_done=9)
    assert read_progress(str(tmp_path / "p.json"))["frames_done"] == 9
    assert Progress(str(tmp_path / "p.json")).state["stage"] == "processing"  # reloads after a restart
    jm = _jm(tmp_path)
    job, d = uploads.new_job_dir(jm.dir)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    Progress(os.path.join(d, "progress.json")).update(force=True, stage="processing", pid=dead.pid)
    s = jm.status(job)
    assert s["stage"] == "failed" and "stopped unexpectedly" in s["error"]


# ------------------------------------------------------------------ 18. cleanup
def test_cleanup_of_expired_uploads(tmp_path):
    up = tmp_path / "uploads"
    now = time.time()
    for name, age_h, stage in [("old", 30, "completed"), ("fresh", 1, "completed"), ("running", 30, "processing"),
                               ("abandoned", 60, "processing")]:
        d = up / name
        d.mkdir(parents=True)
        (d / "input.mp4").write_bytes(b"x")
        (d / "progress.json").write_text(json.dumps(dict(stage=stage)))
        os.utime(d, (now - age_h * 3600, now - age_h * 3600))
    removed = uploads.cleanup_expired(str(up), 24, now=now)
    assert sorted(removed) == ["abandoned", "old"]
    assert sorted(os.listdir(up)) == ["fresh", "running"]


def test_gemini_tools_survive_sdk_deepcopy(rd):
    """Regression: bound methods made the SDK deep-copy the sqlite connection (TypeError: cannot pickle)."""
    import copy
    import inspect
    from google.genai import types
    t = Tools(rd)
    fns = t.as_functions()
    copy.deepcopy(types.GenerateContentConfig(tools=fns))
    assert [f.__name__ for f in fns] == Tools.NAMES
    for f in fns:
        m = getattr(t, f.__name__)
        assert f.__doc__ == m.__doc__ and inspect.signature(f) == inspect.signature(m)
    assert fns[Tools.NAMES.index("list_alerts")](rule_id="B01") == t.list_alerts("B01")


def test_gemini_client_is_kept_alive(rd, monkeypatch):
    """Regression: a temporary client was closed before the request ('client has been closed')."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-real-key")
    an = Analyst(rd, yaml.safe_load(open("config/app.yaml")))
    seen = {}

    class Resp:
        function_calls = None
        text = '{"summary": "Two cars and several people were observed.", "observed_facts": ["2 cars"], ' \
               '"interpretation": "none", "needs_review": false, "review_reason": "n/a"}'

    state = {"closed": False}

    class Models:  # like the SDK: holds the shared transport, not the Client that closes it on __del__
        def generate_content(self, model, contents, config):
            assert not state["closed"], "client was closed before the request"
            if config.tools:
                seen["tools"] = len(config.tools[0].function_declarations)
            return Resp()

    class Client:
        def __init__(self):
            state["closed"] = False
            self.models = Models()

        def __del__(self):
            state["closed"] = True

    monkeypatch.setattr(an, "_client", lambda: Client())
    s = an.summary(refresh=True)
    assert s["provider"] == "gemini" and s["text"].startswith("Two cars") and "llm_error" not in s
    r = an.ask("how many cars were there in the footage")
    assert r["provider"].startswith("gemini") and seen["tools"] == len(Tools.NAMES)


def test_gemini_tool_loop_runs_allowlisted_tools(rd, monkeypatch):
    """The manual loop executes the model's function calls through Tools.run and feeds results back."""
    from google.genai import types
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-real-key")
    an = Analyst(rd, yaml.safe_load(open("config/app.yaml")))
    sent = []

    def resp(calls=None, text=None):
        parts = [types.Part(function_call=types.FunctionCall(name=n, args=a)) for n, a in (calls or [])] or \
            [types.Part.from_text(text=text)]
        return types.GenerateContentResponse(candidates=[types.Candidate(content=types.Content(role="model",
                                                                                                parts=parts))])
    script = [resp(calls=[("count_objects", {"class_name": "car"}), ("drop_tables", {}),
                          ("list_alerts", {"rule_id": "B01", "sql": "DELETE FROM alerts"})]),
              resp(text="There was 1 car; alert #1 is B01.")]

    class Models:
        def generate_content(self, model, contents, config):
            sent.append(list(contents))
            return script[len(sent) - 1]

    class Client:
        models = Models()
    monkeypatch.setattr(an, "_client", lambda: Client())
    r = an.ask("how many cars?")
    assert r["text"] == "There was 1 car; alert #1 is B01." and r["provider"].startswith("gemini")
    assert [c["tool"] for c in r["tool_calls"]] == ["count_objects", "list_alerts"]   # unknown tool never ran
    fr = [p.function_response for p in sent[1][-1].parts]
    assert fr[0].response["result"] == {"car": {"tracks": 1, "identities": 1}}
    assert "unknown tool" in fr[1].response["result"]["error"]
    assert rd.one("SELECT count(*) FROM alerts") > 0 and r["alert_ids"] == [1]


def test_runs_from_older_pipeline_versions_load(tmp_path):
    """Regression: a run made before tracks.online_identity / alert_updates existed crashed the dashboard."""
    ctx = make_run(tmp_path / "r", seconds=20)
    con = sqlite3.connect(ctx.db)
    con.execute("ALTER TABLE tracks DROP COLUMN online_identity")
    con.execute("DROP TABLE alert_updates")
    con.commit()
    con.close()
    rd = RunData(ctx.dir)
    assert rd.feed() and rd.overview()["tracks"] and rd.alerts() and rd.identity_of()
    assert all(a["history"] == [] for a in rd.alerts())


def test_gemini_retired_model_falls_back(rd, monkeypatch):
    """A model that returns 404 NOT_FOUND (retired for new keys) is skipped for the next configured model."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-real-key")
    cfg = yaml.safe_load(open("config/app.yaml"))
    cfg["llm"].update(model="old-model", fallback_models=["new-model"])
    an = Analyst(rd, cfg)
    tried = []

    class Resp:
        function_calls = None
        text = "OK"

    class Models:
        def generate_content(self, model, **kw):
            tried.append(model)
            if model == "old-model":
                raise RuntimeError("404 NOT_FOUND. models/old-model is no longer available to new users")
            return Resp()

    class Client:
        models = Models()
    monkeypatch.setattr(an, "_client", lambda: Client())
    ok, msg = an.test_connection()
    assert ok and "new-model" in msg and tried == ["old-model", "new-model"]
    an.ask("how many cars?")
    assert tried[-1] == "new-model" and "old-model" not in tried[2:]  # remembered for later calls
