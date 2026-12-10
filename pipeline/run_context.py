"""Per-run output isolation. Every pipeline execution gets a unique run_id and its own folder:

    data/runs/<run_id>/
        run.json            metadata: video, model/config, annotation availability, status, summary
        config/             exact settings/rules/tracker(/zones) yaml used
        security.db         this run's SQLite (frames, detections, tracks, events, alerts, telemetry, run_meta)
        tracks.csv          raw per-frame YOLO+ByteTrack output
        tracks_stitched.csv same + stitched_id
        alerts.csv          alerts table export
        frames/             thumbnails / evidence frames (paths in the db are relative to the run folder)
        console.log         the live feed, ANSI colours stripped

A run folder is never reused: an existing folder makes the run fail before anything is written.
data/runs/index.csv gets one appended line per finished run (completed or failed).
"""
import csv
import datetime as dt
import json
import os
import platform
import re
import shutil
import sys

INDEX_FIELDS = ["run_id", "started_at", "finished_at", "status", "video", "has_annotations", "max_seconds",
                "frames_indexed", "person_tracks", "alerts", "runtime_s"]
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def make_run_id(video, now=None):
    stem = os.path.splitext(os.path.basename(video))[0]
    return f"{(now or dt.datetime.now()).strftime('%Y%m%d-%H%M%S')}_{_SAFE.sub('-', stem)}"


def video_info(path):
    info = dict(path=path, name=os.path.basename(path), exists=os.path.exists(path))
    if not info["exists"]:
        return info
    st = os.stat(path)
    info.update(size_bytes=st.st_size, modified=dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"))
    try:
        import cv2
        cap = cv2.VideoCapture(path)
        fps, n = cap.get(cv2.CAP_PROP_FPS) or 0.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        info.update(fps=round(fps, 3), frames=n, width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), duration_s=round(n / fps, 2) if fps else None)
        cap.release()
    except Exception as e:  # metadata must never break a run
        info["probe_error"] = repr(e)
    return info


def find_annotations(video, ann_dir):
    """Ground-truth files are matched by video name: <ann_dir>/<stem>.*"""
    stem = os.path.splitext(os.path.basename(video))[0]
    if not os.path.isdir(ann_dir):
        return []
    return sorted(os.path.join(ann_dir, f) for f in os.listdir(ann_dir) if f.startswith(stem + "."))


def _write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


class _Tee:
    """Copies stdout to console.log (ANSI colour codes stripped)."""
    _ansi = re.compile(r"\x1b\[[0-9;]*m")

    def __init__(self, stream, path):
        self.stream, self.f = stream, open(path, "a")

    def write(self, s):
        self.stream.write(s)
        self.f.write(self._ansi.sub("", s))

    def flush(self):
        self.stream.flush()
        self.f.flush()

    def close(self):
        self.f.close()


class RunContext:
    def __init__(self, runs_root, video, settings, config_files, run_id=None, argv=None, max_seconds=None):
        explicit = run_id is not None
        base = _SAFE.sub("-", run_id) if explicit else make_run_id(video)
        os.makedirs(runs_root, exist_ok=True)
        self.root, rid, k = runs_root, base, 1
        while True:  # NOTE: os.makedirs(exist_ok=False) is the atomic "never reuse a folder" guard
            try:
                os.makedirs(os.path.join(runs_root, rid))
                break
            except FileExistsError:
                if explicit:
                    raise FileExistsError(f"run folder already exists: {os.path.join(runs_root, rid)}")
                k += 1
                rid = f"{base}-{k}"
        self.run_id, self.dir = rid, os.path.join(runs_root, rid)
        self.db = os.path.join(self.dir, "security.db")
        self.tracks_csv = os.path.join(self.dir, "tracks.csv")
        self.alerts_csv = os.path.join(self.dir, "alerts.csv")
        self.frames_dir = os.path.join(self.dir, "frames")
        self.console_log = os.path.join(self.dir, "console.log")
        self.json_path = os.path.join(self.dir, "run.json")
        os.makedirs(self.frames_dir)
        cfg_dir = os.path.join(self.dir, "config")
        os.makedirs(cfg_dir)
        copied = {}
        for key, path in config_files.items():
            if path and os.path.exists(path):
                dst = os.path.join(cfg_dir, f"{key}.yaml")
                shutil.copyfile(path, dst)
                copied[key] = dict(source=path, copy=os.path.relpath(dst, self.dir))
        ann = find_annotations(video, settings.get("annotations_dir", "data/annotations"))
        try:
            import ultralytics
            ul_version = ultralytics.__version__
        except Exception:
            ul_version = None
        self.meta = dict(
            run_id=rid, status="running", started_at=dt.datetime.now().isoformat(timespec="seconds"),
            finished_at=None, argv=argv, max_seconds=max_seconds,
            video=video_info(video),
            annotations=dict(available=bool(ann), files=ann),
            model=dict(weights=settings.get("model"), imgsz=settings.get("imgsz"), conf=settings.get("conf"),
                       classes=settings.get("classes"), tracker=settings.get("tracker"),
                       track_fps=settings.get("track_fps"), index_fps=settings.get("index_fps"),
                       ultralytics=ul_version),
            config_files=copied, settings=settings,
            python=sys.version.split()[0], platform=platform.platform(),
            outputs=dict(db="security.db", tracks_csv="tracks.csv", tracks_stitched_csv="tracks_stitched.csv",
                         alerts_csv="alerts.csv", frames_dir="frames", console_log="console.log"),
            summary=None, error=None)
        _write_json(self.json_path, self.meta)
        self._tee = None

    def meta_rows(self):
        """Flat key/value pairs for the db's run_meta table, so each db describes itself."""
        m, v = self.meta, self.meta["video"]
        return {"run_id": m["run_id"], "started_at": m["started_at"], "video_path": v["path"], "video_name": v["name"],
                "has_annotations": str(m["annotations"]["available"]),
                "annotation_files": json.dumps(m["annotations"]["files"]), "model": json.dumps(m["model"]),
                "max_seconds": str(m["max_seconds"])}

    def start_console_log(self):
        self._tee = _Tee(sys.stdout, self.console_log)
        sys.stdout = self._tee

    def stop_console_log(self):
        if self._tee is not None:
            sys.stdout = self._tee.stream
            self._tee.close()
            self._tee = None

    def finish(self, status, summary=None, error=None):
        self.meta.update(status=status, finished_at=dt.datetime.now().isoformat(timespec="seconds"),
                         summary=summary, error=error)
        _write_json(self.json_path, self.meta)
        s = summary or {}
        row = dict(run_id=self.run_id, started_at=self.meta["started_at"], finished_at=self.meta["finished_at"],
                   status=status, video=self.meta["video"]["name"],
                   has_annotations=self.meta["annotations"]["available"], max_seconds=self.meta["max_seconds"],
                   frames_indexed=s.get("frames_indexed"), person_tracks=s.get("person_tracks"),
                   alerts=s.get("alerts"), runtime_s=s.get("runtime_s"))
        index = os.path.join(self.root, "index.csv")
        new = not os.path.exists(index)
        with open(index, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=INDEX_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


def list_runs(runs_root):
    index = os.path.join(runs_root, "index.csv")
    if not os.path.exists(index):
        return []
    with open(index, newline="") as f:
        return list(csv.DictReader(f))


def resolve_db(runs_root, run=None, db=None):
    """--db wins, then --run <run_id>, else the latest completed run. Returns (db_path, run_id or None)."""
    if db:
        return db, None
    if run:
        path = os.path.join(runs_root, run, "security.db")
        if not os.path.exists(path):
            raise FileNotFoundError(f"no such run: {run} (looked for {path})")
        return path, run
    done = [r for r in list_runs(runs_root) if r["status"] == "completed"]
    if not done:
        raise FileNotFoundError(f"no completed runs in {runs_root}; pass --run or --db")
    rid = done[-1]["run_id"]
    return os.path.join(runs_root, rid, "security.db"), rid
