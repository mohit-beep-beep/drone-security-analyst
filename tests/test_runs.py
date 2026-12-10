"""Run isolation: each pipeline execution writes only into its own runs_root/<run_id>/ folder."""
import csv, glob, json, os, sqlite3
import pytest
from db import store
from pipeline import run_pipeline
from pipeline.run_context import RunContext, find_annotations, list_runs, resolve_db

VIDEOS = sorted(glob.glob("data/videos/*.mp4"))
LEGACY = ["data/security.db", "data/frames", "data/ablation", "data/runs"] + glob.glob("data/tracks_*.csv")


def _fingerprint(paths):
    """(path, size, mtime) of every file under the given paths."""
    out = set()
    for p in paths:
        files = [p] if os.path.isfile(p) else [os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs]
        for f in files:
            st = os.stat(f)
            out.add((f, st.st_size, st.st_mtime_ns))
    return out


def _run(video, root, secs=4, run_id=None):
    args = ["--video", video, "--runs-root", str(root), "--max-seconds", str(secs), "--quiet"]
    return run_pipeline.main(args + (["--run-id", run_id] if run_id else []))


@pytest.mark.skipif(len(VIDEOS) < 2, reason="needs two videos in data/videos")
def test_two_videos_are_isolated_and_nothing_else_is_touched(tmp_path):
    before = _fingerprint(LEGACY)
    a, b = _run(VIDEOS[0], tmp_path), _run(VIDEOS[1], tmp_path)
    assert _fingerprint(LEGACY) == before  # legacy db/frames/csv/ablation/data/runs untouched
    assert a.dir != b.dir and os.listdir(tmp_path) and len(list_runs(str(tmp_path))) == 2
    for ctx, video in ((a, VIDEOS[0]), (b, VIDEOS[1])):
        names = set(os.listdir(ctx.dir))
        assert {"run.json", "security.db", "tracks.csv", "tracks_stitched.csv", "alerts.csv", "frames",
                "console.log", "config"} <= names
        meta = json.load(open(ctx.json_path))
        assert meta["status"] == "completed" and meta["video"]["name"] == os.path.basename(video)
        assert meta["run_id"] in ctx.dir and meta["summary"]["frames_indexed"] > 0
        assert set(os.listdir(os.path.join(ctx.dir, "config"))) >= {"settings.yaml", "rules.yaml", "tracker.yaml"}
        con = sqlite3.connect(ctx.db)
        assert dict(con.execute("select key, value from run_meta"))["video_name"] == os.path.basename(video)
        assert con.execute("select max(video_ts) from frames").fetchone()[0] <= 4.0  # only this run's frames
        for (p,) in con.execute("select thumb_path from frames where thumb_path is not null"):
            assert not os.path.isabs(p) and os.path.exists(os.path.join(ctx.dir, p))  # relative to run folder
        rows = list(csv.DictReader(open(ctx.tracks_csv)))
        assert rows and {"frame_idx", "track_id", "class_name", "x1"} <= rows[0].keys()
        assert "run_id:" in open(ctx.console_log).read()


@pytest.mark.skipif(not VIDEOS, reason="no video in data/videos")
def test_explicit_run_id_never_reused(tmp_path):
    _run(VIDEOS[0], tmp_path, secs=1, run_id="fixed")
    with pytest.raises(FileExistsError):
        _run(VIDEOS[0], tmp_path, secs=1, run_id="fixed")
    assert len(list_runs(str(tmp_path))) == 1


def test_auto_run_ids_get_suffix_not_reuse(tmp_path):
    s = {"annotations_dir": str(tmp_path / "ann")}
    a = RunContext(str(tmp_path), "x/clip.mp4", s, {})
    b = RunContext(str(tmp_path), "x/clip.mp4", s, {})  # same second -> must not share a folder
    assert a.dir != b.dir and os.path.isdir(a.dir) and os.path.isdir(b.dir)


def test_failed_run_is_marked_failed(tmp_path):
    with pytest.raises(Exception):
        _run("data/videos/does_not_exist.mp4", tmp_path, secs=1)
    (r,) = list_runs(str(tmp_path))
    assert r["status"] == "failed"
    meta = json.load(open(os.path.join(tmp_path, r["run_id"], "run.json")))
    assert meta["status"] == "failed" and meta["error"] and meta["video"]["exists"] is False


def test_annotation_detection(tmp_path):
    ann = tmp_path / "ann"
    ann.mkdir()
    (ann / "VIRAT_X.geom.yml").write_text("x")
    (ann / "VIRAT_X_other.geom.yml").write_text("x")  # different video sharing a prefix: not matched
    assert [os.path.basename(f) for f in find_annotations("v/VIRAT_X.mp4", str(ann))] == ["VIRAT_X.geom.yml"]
    assert find_annotations("v/VIRAT_Y.mp4", str(ann)) == []


def test_resolve_db_latest_completed(tmp_path):
    s = {"annotations_dir": "none"}
    a = RunContext(str(tmp_path), "a.mp4", s, {})
    open(a.db, "w").close()
    a.finish("completed", {})
    b = RunContext(str(tmp_path), "b.mp4", s, {})
    b.finish("failed")
    assert resolve_db(str(tmp_path))[1] == a.run_id           # failed runs are skipped
    assert resolve_db(str(tmp_path), run=a.run_id)[1] == a.run_id
    with pytest.raises(FileNotFoundError):
        resolve_db(str(tmp_path), run="nope")


def test_readonly_connect_does_not_alter_db(tmp_path):
    p = str(tmp_path / "old.db")
    sqlite3.connect(p).execute("create table frames(x)").connection.commit()
    before = os.stat(p).st_mtime_ns
    con = store.connect_readonly(p)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("create table y(z)")
    assert os.stat(p).st_mtime_ns == before
