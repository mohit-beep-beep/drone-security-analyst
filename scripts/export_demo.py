"""Copy the verified demo run into demo_runs/ so a deployment can serve it without data/runs or the video.

    python scripts/export_demo.py            # latest valid run of the configured demo video(s)
    python scripts/export_demo.py --run <run_id>

Copies run.json, security.db, config/, frames/ (thumbnails), eval/, ai/ and the small CSVs. Never copies videos.
NOTE: the thumbnails are frames of the VIRAT video. Check the VIRAT release agreement before publishing them.
"""
import argparse, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from service.runs import abspath, load_app_config, scan_runs, select_demo_run  # noqa: E402

KEEP = ["run.json", "security.db", "alerts.csv", "console.log", "config", "frames", "eval", "ai"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--dest", default="demo_runs")
    a = ap.parse_args()
    cfg = load_app_config()
    roots = [cfg["runs_roots"][0]]
    if a.run:
        picks = [r for r in scan_runs(roots) if r["run_id"] == a.run and r["valid"]]
    else:
        vids = [cfg["demo"]["primary_video"]] + list(cfg["demo"].get("extra_videos") or [])
        picks = [r for r in (select_demo_run(roots, v) for v in vids) if r]
    if not picks:
        sys.exit("no valid run to export")
    for r in picks:
        dst = os.path.join(abspath(a.dest), r["run_id"])
        if os.path.exists(dst):
            print(f"exists, skipped: {dst}")
            continue
        os.makedirs(dst)
        for name in KEEP:
            src = os.path.join(r["dir"], name)
            if os.path.isdir(src):
                shutil.copytree(src, os.path.join(dst, name))
            elif os.path.exists(src):
                shutil.copy2(src, os.path.join(dst, name))
        size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(dst) for f in fs) / 1e6
        print(f"exported {r['run_id']} -> {dst} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
