"""Background analysis jobs for uploaded videos.

One job = one folder <uploads_dir>/<job_id>/ holding the uploaded files, job.json (inputs) and progress.json
(stage + counters, rewritten atomically by the worker and the pipeline). The dashboard only ever reads those
files, so progress survives Streamlit reruns and browser refreshes (the job id is kept in the URL).

Concurrency: at most `max_active_jobs` (default 1) run at once. The slot is a lock file created with O_EXCL,
so two sessions cannot both start a job; extra jobs wait in the 'queued' stage and are started by pump().
"""
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time

from pipeline.progress import Progress, read as read_progress
from service import uploads
from service.runs import ROOT, abspath

ACTIVE = {"processing", "indexing", "generating_summary", "pipeline_done"}
LOCK = ".active.lock"


def _pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (OSError, ValueError):
        return False
    try:  # a finished child we started stays a zombie until reaped; reap it so it reads as dead
        done, _ = os.waitpid(int(pid), os.WNOHANG)
        return done == 0
    except ChildProcessError:
        return True  # not our child (another server process started it): kill(0) said it exists
    except OSError:
        return False


class JobManager:
    def __init__(self, app_cfg, runs_root=None, python=None):
        up = app_cfg["upload"]
        self.limits = up
        self.dir = abspath(up["uploads_dir"])
        self.runs_root = abspath(runs_root or app_cfg["runs_roots"][0])
        self.max_active = int(up.get("max_active_jobs", 1))
        self.python = python or sys.executable
        os.makedirs(self.dir, exist_ok=True)

    # ---------- paths ----------
    def job_dir(self, job_id):
        if not job_id or not all(c in "0123456789abcdef" for c in job_id):
            raise ValueError("bad job id")
        return os.path.join(self.dir, job_id)

    def _progress(self, job_id):
        return Progress(os.path.join(self.job_dir(job_id), "progress.json"), min_interval_s=0)

    # ---------- create / validate ----------
    def create(self, video_bytes, filename, telemetry_bytes=None, telemetry_name=None):
        """Store the upload, validate it, then queue it. Returns (job_id, status dict)."""
        job_id, d = uploads.new_job_dir(self.dir)
        prog = self._progress(job_id)
        vpath = os.path.join(d, "input.mp4")
        with open(vpath, "wb") as f:
            f.write(video_bytes)
        prog.update(force=True, job_id=job_id, stage="uploaded", filename=os.path.basename(filename or ""),
                    created_at=time.time())
        prog.update(force=True, stage="validating")
        info, errors = uploads.validate_video(vpath, self.limits)
        tpath, tel_rows = None, None
        if telemetry_bytes is not None:
            if len(telemetry_bytes) > self.limits.get("telemetry_max_mb", 2) * 1e6:
                errors.append(f"telemetry CSV exceeds {self.limits.get('telemetry_max_mb', 2)} MB")
            else:
                tpath = os.path.join(d, "telemetry.csv")
                with open(tpath, "wb") as f:
                    f.write(telemetry_bytes)
                from pipeline.telemetry_sim import validate_telemetry_csv
                tel_rows, terr = validate_telemetry_csv(tpath)
                errors += [f"telemetry: {e}" for e in terr]
        if errors:
            try:
                os.remove(vpath)  # NOTE: rejected uploads are not kept
            except OSError:
                pass
            prog.update(force=True, stage="rejected", errors=errors, video_info=info, finished_at=time.time())
            return job_id, self.status(job_id)
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        run_id = f"{stamp}_upload-{job_id[:8]}_{uploads.safe_stem(filename)}"
        job = dict(job_id=job_id, video=vpath, telemetry=tpath, telemetry_name=telemetry_name,
                   telemetry_rows=len(tel_rows) if tel_rows else None, run_id=run_id, runs_root=self.runs_root,
                   filename=os.path.basename(filename or ""), video_info=info)
        with open(os.path.join(d, "job.json"), "w") as f:
            json.dump(job, f, indent=2)
        prog.update(force=True, stage="queued", run_id=run_id, video_info=info, queued_at=time.time(),
                    telemetry_source="csv" if tpath else "simulated")
        self.pump()
        return job_id, self.status(job_id)

    # ---------- scheduling ----------
    def _acquire(self, job_id):
        lock = os.path.join(self.dir, LOCK)
        for _ in range(2):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    holder = json.load(open(lock))
                except (OSError, ValueError):
                    holder = {}
                st = read_progress(os.path.join(self.dir, holder.get("job_id", "x"), "progress.json")) or {}
                stale = (not _pid_alive(holder.get("pid")) and time.time() - holder.get("t", 0) > 10) or \
                    st.get("stage") in uploads.TERMINAL
                if stale:
                    try:
                        os.remove(lock)
                    except OSError:
                        pass
                    continue
                return False
            with os.fdopen(fd, "w") as f:
                json.dump(dict(job_id=job_id, pid=None, t=time.time()), f)
            return True
        return False

    def _set_lock_pid(self, job_id, pid):
        with open(os.path.join(self.dir, LOCK), "w") as f:
            json.dump(dict(job_id=job_id, pid=pid, t=time.time()), f)

    def active_job(self):
        lock = os.path.join(self.dir, LOCK)
        try:
            holder = json.load(open(lock))
        except (OSError, ValueError):
            return None
        st = self.status(holder.get("job_id")) if holder.get("job_id") else None
        return holder.get("job_id") if st and st["stage"] not in uploads.TERMINAL else None

    def pump(self):
        """Start the oldest queued job if the processing slot is free. Safe to call on every page refresh."""
        queued = []
        for name in os.listdir(self.dir):
            p = read_progress(os.path.join(self.dir, name, "progress.json"))
            if p and p.get("stage") == "queued":
                queued.append((p.get("queued_at", 0), name))
        for _, job_id in sorted(queued)[: self.max_active]:
            if not self._acquire(job_id):
                return None
            d = self.job_dir(job_id)
            log = open(os.path.join(d, "worker.log"), "ab")
            proc = subprocess.Popen([self.python, "-m", "service.worker", "--job-dir", d], cwd=ROOT,
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self._set_lock_pid(job_id, proc.pid)
            self._progress(job_id).update(force=True, stage="processing", pid=proc.pid, started_at=time.time())
            return job_id
        return None

    # ---------- status ----------
    def status(self, job_id):
        p = read_progress(os.path.join(self.job_dir(job_id), "progress.json"))
        if p is None:
            return None
        if p.get("stage") in ACTIVE and p.get("pid") and not _pid_alive(p["pid"]):
            p2 = read_progress(os.path.join(self.job_dir(job_id), "progress.json")) or p  # re-read: may have finished
            if p2.get("stage") in ACTIVE:
                tail = ""
                try:
                    tail = open(os.path.join(self.job_dir(job_id), "worker.log")).read()[-600:]
                except OSError:
                    pass
                self._progress(job_id).update(force=True, stage="failed",
                                              error="the analysis process stopped unexpectedly. " + tail.strip())
                self._release(job_id)
                p2 = read_progress(os.path.join(self.job_dir(job_id), "progress.json"))
            p = p2
        if p.get("stage") == "queued":
            ahead = 0
            for name in os.listdir(self.dir):
                q = read_progress(os.path.join(self.dir, name, "progress.json"))
                if q and q.get("stage") == "queued" and q.get("queued_at", 0) < p.get("queued_at", 0):
                    ahead += 1
            p["queue_position"] = ahead + 1
        return p

    def _release(self, job_id):
        lock = os.path.join(self.dir, LOCK)
        try:
            if json.load(open(lock)).get("job_id") == job_id:
                os.remove(lock)
        except (OSError, ValueError):
            pass

    def cancel(self, job_id):
        st = self.status(job_id)
        if st and st.get("pid") and st["stage"] in ACTIVE:
            try:
                os.killpg(int(st["pid"]), signal.SIGTERM)
            except OSError:
                pass
        self._progress(job_id).update(force=True, stage="failed", error="cancelled by the user")
        self._release(job_id)

    def cleanup(self):
        active = self.active_job()
        return uploads.cleanup_expired(self.dir, self.limits.get("retention_hours", 24),
                                       keep=(active,) if active else ())
