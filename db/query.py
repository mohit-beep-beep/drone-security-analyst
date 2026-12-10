"""CLI: python -m db.query [--run RUN_ID | --db PATH] --class car | --from 00:00 --to 00:05 | --track 7 | --alerts | --events
       python -m db.query --list-runs
Without --run/--db it reads the latest completed run in data/runs/. Databases are opened read-only."""
import argparse, json, sys, yaml
from db import store
from pipeline.run_context import list_runs, resolve_db


def hms(s):
    p = s.split(":")
    return ":".join([x.zfill(2) for x in p] + ["00"] * (3 - len(p)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run_id under the runs root (default: latest completed run)")
    ap.add_argument("--runs-root")
    ap.add_argument("--db", default=None, help="explicit db file (e.g. a legacy or ablation db)")
    ap.add_argument("--list-runs", action="store_true")
    ap.add_argument("--class", dest="cls")
    ap.add_argument("--from", dest="t0")
    ap.add_argument("--to", dest="t1")
    ap.add_argument("--track", type=int)
    ap.add_argument("--alerts", action="store_true")
    ap.add_argument("--events", action="store_true")
    a = ap.parse_args()
    root = a.runs_root or yaml.safe_load(open("config/settings.yaml"))["runs_root"]
    if a.list_runs:
        for r in list_runs(root):
            print(f"{r['run_id']:55s} {r['status']:9s} annotations={r['has_annotations']:5s} "
                  f"person_tracks={r['person_tracks']} alerts={r['alerts']}")
        return
    path, rid = resolve_db(root, a.run, a.db)
    print(f"# db: {path}" + (f"  (run {rid})" if rid else ""), file=sys.stderr)
    con = store.connect_readonly(path)
    if a.alerts:
        for r in store.q_alerts(con):
            span = f" (until {r['last_time']}, {len(json.loads(r['track_ids'] or '[]'))} track ids)" if r["n_updates"] else ""
            print(f"[{r['sim_time']}] {r['severity'].upper()} · {r['rule_id']} {r['message']}{span}  Evidence: frames {r['evidence_frames']}")
    elif a.events:
        for r in store.q_events(con):
            print(f"[{r['sim_time']}] {r['message']}")
    elif a.cls:
        rows = store.q_by_class(con, a.cls)
        for r in rows: print(r)
        print(f"{len(rows)} detections")
    elif a.track is not None:
        rows = store.q_by_track(con, a.track)
        for r in rows: print(r)
        print(f"{len(rows)} detections")
    elif a.t0 or a.t1:
        rows = store.q_by_time(con, hms(a.t0 or "00:00:00"), hms(a.t1 or "23:59:59"))
        for r in rows: print(r)
        print(f"{len(rows)} frames")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
