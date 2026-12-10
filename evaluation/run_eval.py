"""Phase 2 evaluation of one pipeline run against its VIRAT annotations.

    python -m evaluation.run_eval [--run RUN_ID]      (default: latest completed run that has annotations)

Writes a NEW folder data/runs/<run_id>/eval/<stamp>/ (never overwrites):
  metrics.json         everything below in one file
  detection_mot.csv    detection P/R/F1 + CLEAR MOT + IDF1 per class and prediction variant (raw / confirmed / stitched)
  gt_events.csv        ground-truth events: human-labelled loitering (B01) + oracle-rule episodes (B02-B05) + GT objects
  rule_metrics.csv     per-rule alert precision / recall / F1 / time-to-detect
  loiter_sweep.csv     B01 threshold sweep vs human labels, for YOLO tracks and for GT tracks (oracle)
  alert_matches.csv    TP / FP / duplicate outcome of every evaluated alert
  report.md            human-readable summary
"""
import argparse
import csv
import datetime as dt
import json
import os
import sqlite3

import yaml

from evaluation import events as ev
from evaluation import mot, replay
from evaluation.gt_virat import ViratGT
from pipeline.run_context import list_runs

TRACK_RULES = ["B01", "B02", "B03", "B04", "B05"]


def _ro(path):
    return sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True)


def pick_run(runs_root, run):
    if run:
        return run
    ok = [r for r in list_runs(runs_root) if r["status"] == "completed" and r["has_annotations"] == "True"
          and not r.get("max_seconds")]
    if not ok:
        raise SystemExit("no completed full-length run with annotations; pass --run")
    return ok[-1]["run_id"]


def load_preds(run_dir, con):
    """{variant: {frame_idx: [(pred_id, class, box)]}} for raw / confirmed / stitched ids."""
    confirmed = {r[0]: r[1] for r in con.execute("SELECT track_id, stitched_id FROM tracks")}
    out = {"raw": {}, "confirmed": {}, "stitched": {}}
    with open(os.path.join(run_dir, "tracks.csv"), newline="") as f:
        for r in csv.DictReader(f):
            fi, tid = int(r["frame_idx"]), int(r["track_id"])
            item = (r["class_name"], tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))
            out["raw"].setdefault(fi, []).append((tid,) + item)
            if tid in confirmed:
                out["confirmed"].setdefault(fi, []).append((tid,) + item)
                sid = confirmed[tid] if confirmed[tid] is not None else tid
                out["stitched"].setdefault(fi, []).append((sid,) + item)
    return out


def perception(gt, preds, frame_list, cfg):
    rows, mapping = [], {}
    for variant, by_frame in preds.items():
        for cls in ("person", "vehicle"):
            def frames():
                for fi, _ in frame_list:
                    gts, ign = gt.boxes(fi)
                    g = [(gid, box) for gid, c, box in gts if c == cls]
                    other = [box for gid, c, box in gts if c != cls]  # the other class is not FP-able here
                    p = [(pid, box) for pid, pc, box in by_frame.get(fi, []) if cfg["pred_class_map"].get(pc) == cls]
                    yield fi, g, p, ign + other
            m, mp, per_gt = mot.evaluate(frames(), cfg["iou_thr"], cfg["ignore_ioa"], cfg["min_match_frames"])
            rows.append(dict(variant=variant, cls=cls, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                         for k, v in m.items()}))
            if variant == "confirmed":
                mapping.update(mp)
            if variant in ("confirmed", "stitched") and cls == "person":
                rows[-1]["pred_ids_by_gt"] = json.dumps({g: len(v) for g, v in per_gt.items()})
    return rows, mapping


def run(run_id, runs_root, eval_cfg_path, ann_dir=None):
    cfg = yaml.safe_load(open(eval_cfg_path))
    run_dir = os.path.join(runs_root, run_id)
    meta = json.load(open(os.path.join(run_dir, "run.json")))
    settings = yaml.safe_load(open(os.path.join(run_dir, "config", "settings.yaml")))
    rules = yaml.safe_load(open(os.path.join(run_dir, "config", "rules.yaml")))
    if settings["track_fps"] != settings["index_fps"]:
        raise SystemExit("replay needs track_fps == index_fps (tracking-only frames are not stored)")
    stem = os.path.splitext(meta["video"]["name"])[0]
    gt = ViratGT(ann_dir or settings.get("annotations_dir", "data/annotations"), stem, cfg["type_map"])
    fps = meta["video"]["fps"]
    con = _ro(os.path.join(run_dir, "security.db"))
    frame_list = [(fi, ts) for fi, ts in con.execute("SELECT frame_idx, video_ts FROM frames ORDER BY frame_idx")]

    # 1. perception
    det_rows, track_to_gt = perception(gt, load_preds(run_dir, con), frame_list, cfg)

    # 2. replays: YOLO tracks (consistency check) and GT tracks (oracle)
    yolo_frames = replay.frames_from_csv(os.path.join(run_dir, "tracks.csv"), frame_list)
    gt_frames = replay.frames_from_gt(gt, frame_list)
    live = ev.alerts_from_db(con, TRACK_RULES)
    yolo_rep = ev.alerts_from_db(replay.replay(yolo_frames, settings, rules), TRACK_RULES)
    oracle = ev.alerts_from_db(replay.replay(gt_frames, settings, rules), TRACK_RULES)
    count = lambda al: {r: sum(a["rule"] == r for a in al) for r in TRACK_RULES}
    consistency = dict(live=count(live), yolo_replay=count(yolo_rep), oracle=count(oracle))

    # 3. ground-truth events
    persons = set(gt.ids("person"))
    spans = ev.actor_spans(gt.activities, set(cfg["loiter_activities"]), persons, int(cfg["merge_gap_s"] * fps))
    cooldown = rules["B01"]["episode"]["cooldown_s"]
    loiter_s = rules["B01"]["loiter_s"]
    gt_b01 = ev.group_episodes(ev.gt_loiter_events(gt, spans, loiter_s, fps), cooldown)
    oracle_eps = ev.oracle_episodes(oracle)
    ident = {g: g for g in persons | set(gt.ids("vehicle"))}

    # 4. per-rule metrics
    rule_rows, match_rows = [], []

    def add(rule, reference, system, alerts, episodes, mapping):
        m = ev.match(alerts, episodes, cfg["time_tol_s"], mapping)
        for r in m.pop("alert_rows"):
            match_rows.append(dict(rule=rule, reference=reference, system=system, **r))
        m.pop("missed")
        rule_rows.append(dict(rule=rule, reference=reference, system=system,
                              **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}))

    add("B01", "human activity labels", "live (YOLO)", [a for a in live if a["rule"] == "B01"], gt_b01, track_to_gt)
    add("B01", "human activity labels", "oracle (GT tracks)", [a for a in oracle if a["rule"] == "B01"], gt_b01, ident)
    for r in TRACK_RULES:
        add(r, "oracle rules on GT tracks", "live (YOLO)", [a for a in live if a["rule"] == r],
            [e for e in oracle_eps if e["rule"] == r], track_to_gt)

    # 5. loitering threshold sweep (rules replayed, YOLO not re-run)
    sweep = []
    for T in cfg["loiter_sweep_s"]:
        eps = ev.group_episodes(ev.gt_loiter_events(gt, spans, T, fps), cooldown)
        for system, frames_, mapping in (("YOLO tracks", yolo_frames, track_to_gt), ("GT tracks", gt_frames, ident)):
            al = ev.alerts_from_db(replay.replay(frames_, settings, rules, {"B01": {"loiter_s": T}}), ["B01"])
            m = ev.match(al, eps, cfg["time_tol_s"], mapping)
            sweep.append(dict(loiter_s=T, system=system, gt_episodes=m["gt_episodes"], alerts=m["alerts"],
                              tp=m["tp"], fp=m["fp"], fn=m["fn"],
                              **{k: (round(m[k], 3) if m[k] is not None else None)
                                 for k in ("precision", "recall", "f1", "mean_ttd_s")}))

    # 6. write outputs
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = os.path.join(run_dir, "eval", stamp)
    os.makedirs(out)  # exist_ok=False: an evaluation never overwrites another
    gt_rows = [dict(source="human activity labels", rule="B01", region=e["region"], start_s=round(e["start_s"], 2),
                    end_s=round(e["end_s"], 2), actors=" ".join(map(str, sorted(e["actors"])))) for e in gt_b01]
    gt_rows += [dict(source="oracle rules on GT tracks", rule=e["rule"], region=e["region"],
                     start_s=round(e["start_s"], 2), end_s=round(e["end_s"], 2),
                     actors=" ".join(map(str, sorted(e["actors"])))) for e in oracle_eps]
    for gid in sorted(gt.cls):
        fr = [f for f, boxes in gt.geom.items() if any(g == gid for g, _ in boxes)]
        gt_rows.append(dict(source="GT object", rule=gt.cls[gid], region=gt.types[gid],
                            start_s=round(min(fr) / fps, 2), end_s=round(max(fr) / fps, 2), actors=str(gid)))
    _csv(os.path.join(out, "detection_mot.csv"), det_rows)
    _csv(os.path.join(out, "gt_events.csv"), gt_rows)
    _csv(os.path.join(out, "rule_metrics.csv"), rule_rows)
    _csv(os.path.join(out, "loiter_sweep.csv"), sweep)
    _csv(os.path.join(out, "alert_matches.csv"), match_rows)
    result = dict(run_id=run_id, video=meta["video"]["name"], evaluated_at=stamp, eval_config=cfg,
                  frames_evaluated=len(frame_list), gt_persons=len(persons), gt_vehicles=len(gt.ids("vehicle")),
                  replay_consistency=consistency, detection_mot=det_rows, rules=rule_rows, loiter_sweep=sweep)
    with open(os.path.join(out, "metrics.json"), "x") as f:
        json.dump(result, f, indent=2, default=str)
    with open(os.path.join(out, "report.md"), "x") as f:
        f.write(report(result))
    return out, result


def _csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _f(v):
    return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def report(r):
    L = [f"# Evaluation: {r['video']} (run {r['run_id']})", "",
         f"{r['frames_evaluated']} indexed frames; GT: {r['gt_persons']} persons, {r['gt_vehicles']} vehicle(s).", "",
         "## Perception (IoU >= 0.5)", "",
         "| variant | class | precision | recall | F1 | MOTA | IDF1 | ID switches | pred ids | pred ids / GT person |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for d in r["detection_mot"]:
        L.append(f"| {d['variant']} | {d['cls']} | {_f(d['precision'])} | {_f(d['recall'])} | {_f(d['f1'])} | "
                 f"{_f(d['mota'])} | {_f(d['idf1'])} | {d['idsw']} | {d['pred_ids']} | {_f(d['pred_ids_per_gt'])} |")
    L += ["", "## Alerts per rule", "", "| rule | reference | system | alerts | GT episodes | TP | FP (dup) | FN | "
          "precision | recall | F1 | mean TTD s |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["rules"]:
        L.append(f"| {x['rule']} | {x['reference']} | {x['system']} | {x['alerts']} | {x['gt_episodes']} | {x['tp']} | "
                 f"{x['fp']} ({x['duplicates']}) | {x['fn']} | {_f(x['precision'])} | {_f(x['recall'])} | "
                 f"{_f(x['f1'])} | {_f(x['mean_ttd_s'])} |")
    L += ["", "## Loitering threshold sweep (B01 vs human labels)", "",
          "| loiter_s | system | GT episodes | alerts | TP | FP | FN | precision | recall | F1 | mean TTD s |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r["loiter_sweep"]:
        L.append(f"| {x['loiter_s']} | {x['system']} | {x['gt_episodes']} | {x['alerts']} | {x['tp']} | {x['fp']} | "
                 f"{x['fn']} | {_f(x['precision'])} | {_f(x['recall'])} | {_f(x['f1'])} | {_f(x['mean_ttd_s'])} |")
    c = r["replay_consistency"]
    L += ["", "## Replay consistency (alerts per rule)", "", f"- live run: {c['live']}",
          f"- YOLO tracks replayed through the rules: {c['yolo_replay']}", f"- GT tracks (oracle): {c['oracle']}", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--eval-config", default="config/eval.yaml")
    a = ap.parse_args(argv)
    root = a.runs_root or yaml.safe_load(open("config/settings.yaml"))["runs_root"]
    out, result = run(pick_run(root, a.run), root, a.eval_config)
    print(open(os.path.join(out, "report.md")).read())
    print("outputs:", out)


if __name__ == "__main__":
    main()
