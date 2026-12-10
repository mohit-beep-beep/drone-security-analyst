"""Tracking ablation on one clip. Each variant runs the full pipeline in a subprocess with its own settings and
tracker yaml, into its own isolated run folder data/runs/<stamp>_ablation-<variant>_<video>/. The summary goes to a
new data/ablation_results/results_<stamp>.csv. Nothing existing is overwritten. (The first ablation, Dec 10, lives
in the legacy layout under data/ablation/ and is left as is.)

    python scripts/run_ablation.py [--video data/videos/VIRAT_S_000002.mp4] [--only A,B]
"""
import argparse, csv, json, os, subprocess, sys, tempfile, time
import sqlite3
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# name: (overrides of settings.yaml, overrides of config/tracker.yaml)
VARIANTS = {
    "ref_5fps_conf0.3":    ({"track_fps": 5,  "index_fps": 5, "conf": 0.3, "imgsz": 640}, {"track_buffer": 30}),
    "A_15fps_conf0.3":     ({"track_fps": 15, "index_fps": 5, "conf": 0.3, "imgsz": 640}, {"track_buffer": 90}),
    "B_5fps_conf0.1":      ({"track_fps": 5,  "index_fps": 5, "conf": 0.1, "imgsz": 640}, {"track_buffer": 30}),
    "C_15fps_conf0.1_960": ({"track_fps": 15, "index_fps": 5, "conf": 0.1, "imgsz": 960}, {"track_buffer": 90}),
}
# NOTE: track_buffer scales with track_fps so every variant keeps 6 s of lost-track memory (= lost_after_s)


def metrics(d, name, video):
    con = sqlite3.connect(f"file:{os.path.abspath(os.path.join(d, 'security.db'))}?mode=ro", uri=True)
    q = lambda s: con.execute(s).fetchone()[0]
    meta = json.load(open(os.path.join(d, "run.json")))
    raw = set()
    with open(os.path.join(d, "tracks.csv")) as f:
        for r in csv.DictReader(f):
            if r["class_name"] == "person":
                raw.add(r["track_id"])
    durs = sorted(r[0] for r in con.execute("select duration_s from tracks where class_name='person'"))
    return dict(
        variant=name, run_id=meta["run_id"], video=os.path.basename(video),
        raw_person_ids=len(raw),
        person_tracks=q("select count(*) from tracks where class_name='person'"),
        person_identities=q("select count(distinct stitched_id) from tracks where class_name='person'"),
        median_track_s=round(durs[len(durs) // 2], 1) if durs else 0,
        tracks_lt_6s=sum(x < 6 for x in durs),
        alerts=q("select count(*) from alerts"),
        alert_updates=q("select coalesce(sum(n_updates),0) from alerts"),
        stitch_links=q("select count(*) from track_links"),
        runtime_s=meta["summary"]["runtime_s"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="data/videos/VIRAT_S_000002.mp4")
    ap.add_argument("--only", help="comma-separated variant names")
    ap.add_argument("--max-seconds", type=float, help="only the first N seconds (quick check)")
    ap.add_argument("--runs-root", help="default: settings runs_root")
    ap.add_argument("--results-dir", default=os.path.join("data", "ablation_results"))
    a = ap.parse_args()
    os.chdir(ROOT)
    base_s = yaml.safe_load(open("config/settings.yaml"))
    base_t = yaml.safe_load(open("config/tracker.yaml"))
    names = a.only.split(",") if a.only else list(VARIANTS)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    runs_root = a.runs_root or base_s["runs_root"]
    stem = os.path.splitext(os.path.basename(a.video))[0]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:  # variant yaml lives here; the run folder keeps its own copy
        for name in names:
            so, to = VARIANTS[name]
            s_path, t_path = os.path.join(tmp, f"{name}_settings.yaml"), os.path.join(tmp, f"{name}_tracker.yaml")
            yaml.safe_dump(dict(base_t, **to), open(t_path, "w"))
            yaml.safe_dump(dict(base_s, **so, tracker=t_path, runs_root=runs_root), open(s_path, "w"))
            run_id = f"{stamp}_ablation-{name}_{stem}"
            print(f"[{time.strftime('%H:%M:%S')}] running {name} -> {os.path.join(runs_root, run_id)}", flush=True)
            subprocess.run([sys.executable, "-m", "pipeline.run_pipeline", "--video", a.video, "--settings", s_path,
                            "--rules", "config/rules.yaml", "--run-id", run_id, "--quiet"]
                           + (["--max-seconds", str(a.max_seconds)] if a.max_seconds else []),
                           stdout=subprocess.DEVNULL, check=True)  # console.log is inside the run folder
            rows.append(metrics(os.path.join(runs_root, run_id), name, a.video))
            print(rows[-1], flush=True)
    os.makedirs(a.results_dir, exist_ok=True)
    out = os.path.join(a.results_dir, f"results_{stamp}.csv")
    with open(out, "x", newline="") as f:  # "x": never overwrite
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("results:", out)


if __name__ == "__main__":
    main()
