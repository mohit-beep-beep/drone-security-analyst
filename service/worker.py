"""Background worker for one uploaded-video job: python -m service.worker --job-dir data/uploads/<job_id>

Runs the unchanged pipeline entry point into data/runs/<run_id>/ (explicit run id, so a folder can never be
reused), then generates and caches the run summary. Progress goes to <job-dir>/progress.json.
"""
import argparse
import json
import os
import sys
import time
import traceback

from pipeline.progress import Progress


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", required=True)
    a = ap.parse_args(argv)
    job = json.load(open(os.path.join(a.job_dir, "job.json")))
    ppath = os.path.join(a.job_dir, "progress.json")
    prog = Progress(ppath, min_interval_s=0)
    prog.update(stage="processing", pid=os.getpid())
    from service.jobs import JobManager  # noqa: F401  (import check before heavy work)
    try:
        from pipeline import run_pipeline
        args = ["--video", job["video"], "--runs-root", job["runs_root"], "--run-id", job["run_id"], "--quiet",
                "--progress-file", ppath]
        if job.get("telemetry"):
            args += ["--telemetry-csv", job["telemetry"]]
        ctx = run_pipeline.main(args)
        prog = Progress(ppath, min_interval_s=0)  # reload: the pipeline wrote its counters into the same file
        prog.update(stage="generating_summary", run_dir=ctx.dir)
        try:
            from service.analyst import Analyst
            from service.runs import RunData, load_app_config
            rd = RunData(ctx.dir)
            s = Analyst(rd, load_app_config()).summary(refresh=True)
            prog.update(summary_provider=s.get("provider"))
            rd.close()
        except Exception as e:  # NOTE: a summary failure must not fail the analysis; the dashboard regenerates it
            prog.update(summary_error=repr(e))
        prog.update(stage="completed", finished_at=time.time())
    except BaseException as e:
        prog = Progress(ppath, min_interval_s=0)
        prog.update(stage="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:],
                    finished_at=time.time())
        raise
    finally:
        lock = os.path.join(os.path.dirname(a.job_dir.rstrip("/")), ".active.lock")
        try:
            if json.load(open(lock)).get("job_id") == job["job_id"]:
                os.remove(lock)
        except (OSError, ValueError):
            pass
        # NOTE: the uploaded video stays in the job folder (shown in the dashboard) until retention cleanup


if __name__ == "__main__":
    sys.exit(main())
